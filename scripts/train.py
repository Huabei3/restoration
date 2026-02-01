import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

import torch
from torch.cuda.amp import GradScaler, autocast
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opir.data import PairedImageDataset, build_pairs_from_dataset
from opir.losses import OPIRLoss
from opir.models import OPIR
from opir.utils import set_seed
from opir.utils.logging import setup_logger


def _infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def _load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _save_config(config: Dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


def _save_loss_plot(steps: List[int], losses: List[float], out_path: Path) -> None:
    if not steps:
        return
    plt.figure(figsize=(6, 4))
    plt.plot(steps, losses, linewidth=1.0)
    plt.xlabel("iter")
    plt.ylabel("loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


_MAX_PAIRS = {
    "train": {
        # keep legacy caps that used to live in yaml
        "SRRS": 2500,
        "CSD": 2500,
        "derain__all": 13712,
    },
    "eval": {
        "SRRS": 2000,
        "CSD": 2000,
    },
}


def _stable_seed(seed: int, key: str) -> int:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return seed + int(digest[:8], 16)


def _dataset_segmentation(
    train_or_eval: str,
    dataset: str,
    pairs_temp: List[Tuple[str, str]],
    seed: int,
) -> List[Tuple[str, str]]:
    max_pairs = _MAX_PAIRS.get(train_or_eval, {}).get(dataset)
    rng = random.Random(_stable_seed(seed, f"{train_or_eval}:{dataset}"))
    rng.shuffle(pairs_temp)
    if not max_pairs or len(pairs_temp) <= max_pairs:
        return pairs_temp
    pairs = list(pairs_temp)

    return pairs[:max_pairs]


def _build_train_or_eval_pairs(cfg: Dict, train_or_eval: str):
    pairs: List[Tuple[str, str, int]] = []
    root = cfg["dataset_root"]
    seed = cfg.get("seed", 0)
    split = "train" if train_or_eval == "train" else "test"

    dataset_cfg = cfg.get("datasets", {})
    task_map = dataset_cfg.get("task_map", {"derain": 0, "desnow": 1, "dehaze": 2})
    tasks = ["derain", "desnow", "dehaze"]

    for task in tasks:
        datasets = dataset_cfg.get(train_or_eval, {}).get(task, [])
        if isinstance(datasets, str):
            datasets = [datasets]
        if not datasets:
            continue

        task_pairs: List[Tuple[str, str]] = []
        for dataset in datasets:
            pairs_temp = build_pairs_from_dataset(root, dataset, split=split)
            pairs_temp = _dataset_segmentation(train_or_eval, dataset, pairs_temp, seed)
            task_pairs.extend(pairs_temp)

        if task == "derain":
            task_pairs = _dataset_segmentation(train_or_eval, "derain__all", task_pairs, seed)

        task_id = task_map.get(task)
        if task_id is None:
            raise ValueError(f"Task '{task}' missing from task_map.")
        pairs.extend([(inp, gt, task_id) for inp, gt in task_pairs])

    return pairs



def main() -> None:
    parser = argparse.ArgumentParser(description="Train OPIR")
    parser.add_argument("--config", required=True, help="Path to yaml config")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--resume", default=None, help="Path to checkpoint for resuming training")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision training")
    parser.add_argument("--overfit-check", action="store_true",
                    help="Train/eval on a small fixed subset without augmentation")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    set_seed(cfg.get("seed", 0))

    output_dir = Path(cfg["train"]["output_dir"])
    if args.overfit_check:
        output_dir = output_dir / "overfit"
    logger = setup_logger("train", output_dir / "train.log")
    _save_config(cfg, output_dir)

    train_pairs = _build_train_or_eval_pairs(cfg, "train")

    if args.overfit_check:
        train_pairs = list(train_pairs)

        def _take_first_by_token(pairs, token, count):
            picked = []
            for inp, gt, task_id in pairs:
                if token in inp or token in gt:
                    picked.append((inp, gt, task_id))
                    if len(picked) >= count:
                        break
            return picked

        per_dataset = 2
        rain_pairs = _take_first_by_token(train_pairs, "Rain1400", per_dataset)
        snow_pairs = _take_first_by_token(train_pairs, "Snow100K", per_dataset)
        haze_pairs = _take_first_by_token(train_pairs, "OTS_BETA", per_dataset)

        train_pairs = rain_pairs + snow_pairs + haze_pairs
        logger.info(
            "Overfit check enabled: Rain1400=%d Snow100K=%d OTS_BETA=%d total=%d (no augmentation, eval on same pairs).",
            len(rain_pairs),
            len(snow_pairs),
            len(haze_pairs),
            len(train_pairs),
        )



    # 新增：将所有train_pairs写入txt文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    train_pairs_txt = output_dir / f"train_pairs_{timestamp}.txt"
    with open(train_pairs_txt, "w", encoding="utf-8") as f:
        f.write("# args\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
        f.write(f"num_pairs: {len(train_pairs)}\n")
        for inp_path, gt_path, task_id in train_pairs:
            f.write(f"{inp_path} {gt_path} {task_id}\n")
    logger.info(f"All training pairs saved to: {train_pairs_txt.absolute()}")
    if not train_pairs:
        raise RuntimeError("No training pairs found. Check dataset paths or filters.")
    # val_pairs = _build_train_or_eval_pairs(cfg)
    val_pairs = list(train_pairs) if args.overfit_check else _build_train_or_eval_pairs(cfg, "eval")

    

    logger.info(f"Train pairs: {len(train_pairs)}")
    logger.info(f"Val pairs: {len(val_pairs)}")

    train_dataset = PairedImageDataset(
        train_pairs,
        crop_size=cfg["train"]["crop_size"],
        augment=not args.overfit_check,
    )
    if args.overfit_check:
        num_workers_=0
    else:
        num_workers_=cfg["train"].get("num_workers", 4)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=num_workers_,
        pin_memory=True,
        drop_last=True,
        # persistent_workers=args.num_workers > 0,
        # prefetch_factor=2 if args.num_workers > 0 else None,
    )

    val_dataset = None
    val_loader = None
    if val_pairs:
        val_dataset = PairedImageDataset(
            val_pairs,
            crop_size=cfg["train"]["crop_size"],
            augment=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=cfg["train"].get("num_workers", 2),
            pin_memory=True,
        )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model_cfg = cfg["model"]
    model = OPIR(
        num_tasks=model_cfg["num_tasks"],
        task_embed_dim=model_cfg["task_embed_dim"],
        kpn_base_channels=model_cfg["kpn_base_channels"],
        kpn_depth=model_cfg["kpn_depth"],
        kernel_size=model_cfg["kernel_size"],
        scales=tuple(model_cfg["scales"]),
    ).to(device)

    loss_cfg = cfg["loss"]
    criterion = OPIRLoss(
        edge_weight=loss_cfg["edge_weight"],
        freq_weight=loss_cfg["freq_weight"],
        eps=loss_cfg.get("eps", 1e-3),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["lr"],
        betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["max_iters"],
        eta_min=cfg["train"].get("min_lr", 1e-7),
    )

    use_amp = args.amp and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    start_step = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt.get("step", 0))
        if "scheduler" not in ckpt:
            scheduler.last_epoch = start_step - 1

    iterator = _infinite_loader(train_loader)
    model.train()

    last_log_time = time.perf_counter()
    last_log_step = 0
    data_elapsed = 0.0
    compute_elapsed = 0.0
    loss_steps: List[int] = []
    loss_values: List[float] = []
    loss_plot_path = output_dir / "loss_iter.jpg"

    for step in tqdm(range(start_step + 1, cfg["train"]["max_iters"] + 1), desc="Training"):
        data_start = time.perf_counter()
        batch = next(iterator)
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["gt"].to(device, non_blocking=True)
        task_ids = batch["task_id"].to(device, non_blocking=True)
        data_elapsed += time.perf_counter() - data_start

        compute_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            outputs = model(inputs, task_ids)
            loss_dict = criterion(outputs, targets)
            loss = loss_dict["total"]
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()
        compute_elapsed += time.perf_counter() - compute_start

        loss_value = float(loss_dict["total"].item())
        loss_steps.append(step)
        loss_values.append(loss_value)
        _save_loss_plot(loss_steps, loss_values, loss_plot_path)

        if step % cfg["train"]["log_interval"] == 0:
            lr = scheduler.get_last_lr()[0]
            now = time.perf_counter()
            elapsed = now - last_log_time
            steps = step - last_log_step
            step_time = elapsed / max(steps, 1)
            logger.info(
                "iter %d | loss %.4f | lr %.2e | time %.2fs/%d (%.3fs/step) | data %.2fs | compute %.2fs",
                step,
                loss_dict["total"].item(),
                lr,
                elapsed,
                steps,
                step_time,
                data_elapsed,
                compute_elapsed,
            )
            last_log_time = now
            last_log_step = step
            data_elapsed = 0.0
            compute_elapsed = 0.0

        if step % cfg["train"]["save_interval"] == 0:
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
            }
            loss_tag = f"{loss_dict['total'].item():.4f}"
            torch.save(ckpt, output_dir / f"ckpt_step_{step}_loss_{loss_tag}.pt")
            torch.save(ckpt, output_dir / "latest.pt")

    logger.info("Training complete")


if __name__ == "__main__":
    main()
