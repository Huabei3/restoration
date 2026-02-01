import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opir.data import PairedImageDataset, build_pairs_from_dataset
from opir.models import OPIR
from opir.utils import calc_psnr, calc_ssim


def _load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _load_pairs_file(path: Path) -> List[Tuple[str, str, int]]:
    pairs: List[Tuple[str, str, int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            inp_path, gt_path = parts[0], parts[1]
            task_id = int(parts[2])
            pairs.append((inp_path, gt_path, task_id))
    return pairs


def _build_eval_pairs(cfg: Dict):
    root = cfg["dataset_root"]
    dataset_cfg = cfg.get("datasets", {})
    task_map = dataset_cfg.get("task_map", {"derain": 0, "desnow": 1, "dehaze": 2})
    tasks = ["derain", "desnow", "dehaze"]

    all_pairs: List[Tuple[str, str, int]] = []
    for task in tasks:
        datasets = dataset_cfg.get("eval", {}).get(task, [])
        if isinstance(datasets, str):
            datasets = [datasets]
        if not datasets:
            continue
        for dataset in datasets:
            pairs = build_pairs_from_dataset(root, dataset, split="test")
            all_pairs.extend([(inp, gt, task_map[task]) for inp, gt in pairs])

    return all_pairs


def _rgb_to_y(img: torch.Tensor) -> torch.Tensor:
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.clamp(0.0, 1.0)
    array = (tensor.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def _build_task_id_to_name(cfg: Dict) -> Dict[int, str]:
    mapping = cfg.get("datasets", {}).get("task_map", {"derain": 0, "desnow": 1, "dehaze": 2})
    return {v: k for k, v in mapping.items()}


def _save_gray_map(tensor: torch.Tensor, out_path: Path) -> None:
    array = tensor.squeeze(0).clamp(0.0, 1.0).cpu().numpy()
    array = (array * 255.0).round().astype(np.uint8)
    Image.fromarray(array, mode="L").save(out_path)


def _save_kernel_patch(kernel: torch.Tensor, out_path: Path) -> None:
    patch = kernel.view(3, 3)
    patch = (patch - patch.min()) / (patch.max() - patch.min() + 1e-8)
    array = (patch * 255.0).round().cpu().numpy().astype(np.uint8)
    Image.fromarray(array, mode="L").save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OPIR")
    parser.add_argument("--config", required=True, help="Path to yaml config")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--y-channel", action="store_true", help="Compute metrics on Y channel")
    parser.add_argument("--debug", action="store_true", help="Print KPN/TAM debug stats")
    parser.add_argument("--debug-save", type=int, default=0, help="Save debug maps for first N samples")
    parser.add_argument("--overfit-check", action="store_true", help="Evaluate on overfit train_pairs.txt")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.overfit_check:
        pairs_dir = Path("outputs") / "opir_all_in_one" / "overfit"
        pairs_file = pairs_dir / "train_pairs.txt"
        if not pairs_file.exists():
            candidates = sorted(
                pairs_dir.glob("train_pairs_*.txt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                pairs_file = candidates[0]
        if not pairs_file.exists():
            raise FileNotFoundError(f"Overfit pairs file not found: {pairs_file}")
        eval_pairs = _load_pairs_file(pairs_file)
    else:
        eval_pairs = _build_eval_pairs(cfg)
    if not eval_pairs:
        raise RuntimeError("No evaluation pairs found.")
    output_dir = Path(cfg["train"]["output_dir"])
    if args.overfit_check:
        output_dir = output_dir / "overfit"
    output_dir = output_dir / "eval"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_imgs_dir = output_dir / "output_imgs"
    output_imgs_dir.mkdir(parents=True, exist_ok=True)


    dataset = PairedImageDataset(eval_pairs, crop_size=cfg["train"]["crop_size"], augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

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

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    task_id_to_name = _build_task_id_to_name(cfg)
    output_root = Path("outputs") / "imgs"
    debug_root = Path("outputs") / "debug"

    psnr_vals = []
    ssim_vals = []
    pair_records: List[Tuple[str, str, int, float, float]] = []
    saved_images = 0

    debug_state = {"kpn": [], "tam": [], "kpn_in": [], "tam_in": []}
    kpn_calls = {"count": 0}
    tam_calls = {"count": 0}

    def _kpn_hook(_module, inputs, outputs):
        debug_state["kpn_in"].append(inputs[0])
        debug_state["kpn"].append(outputs)
        kpn_calls["count"] += 1

    def _tam_hook(_module, inputs, outputs):
        debug_state["tam_in"].append(inputs)
        debug_state["tam"].append(outputs)
        tam_calls["count"] += 1

    kpn_handle = None
    tam_handle = None
    debug_printed = False
    if args.debug:
        kpn_handle = model.kpn.register_forward_hook(_kpn_hook)
        tam_handle = model.tam.register_forward_hook(_tam_hook)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            inputs = batch["input"].to(device)
            targets = batch["gt"].to(device)
            task_ids = batch["task_id"].to(device)
            input_paths = batch["input_path"]
            gt_paths = batch["gt_path"]

            if args.debug:
                debug_state["kpn"].clear()
                debug_state["tam"].clear()
                debug_state["kpn_in"].clear()
                debug_state["tam_in"].clear()

            outputs_dict = model(inputs, task_ids)
            outputs = outputs_dict["stage2"].clamp(0.0, 1.0)
            targets = targets.clamp(0.0, 1.0)

            for idx in range(outputs.size(0)):
                task_name = task_id_to_name.get(int(task_ids[idx].item()), "unknown")
                out_dir = output_root / task_name
                out_dir.mkdir(parents=True, exist_ok=True)
                gt_path = Path(gt_paths[idx])
                out_path = out_dir / gt_path.name
                _tensor_to_image(outputs[idx]).save(out_path)

                if saved_images < 5:
                    base_name = f"{saved_images:03d}_{gt_path.stem}"
                    _tensor_to_image(inputs[idx]).save(output_imgs_dir / f"{base_name}_input.png")
                    _tensor_to_image(outputs[idx]).save(output_imgs_dir / f"{base_name}_output.png")
                    _tensor_to_image(targets[idx]).save(output_imgs_dir / f"{base_name}_gt.png")
                    saved_images += 1

                if args.debug_save and idx < args.debug_save:
                    dbg_dir = debug_root / task_name
                    dbg_dir.mkdir(parents=True, exist_ok=True)
                    _tensor_to_image(inputs[idx]).save(dbg_dir / f"input_{gt_path.name}")
                    _tensor_to_image(targets[idx]).save(dbg_dir / f"gt_{gt_path.name}")
                    _tensor_to_image(outputs_dict["stage1"][idx]).save(dbg_dir / f"stage1_{gt_path.name}")
                    _tensor_to_image(outputs_dict["stage2"][idx]).save(dbg_dir / f"stage2_{gt_path.name}")
                    _save_gray_map(outputs_dict["um1"][idx], dbg_dir / f"um1_{gt_path.stem}.png")
                    _save_gray_map(outputs_dict["um2"][idx], dbg_dir / f"um2_{gt_path.stem}.png")

                    if debug_state["kpn"]:
                        k1, a1 = debug_state["kpn"][0]
                        k2, a2 = debug_state["kpn"][1] if len(debug_state["kpn"]) > 1 else (None, None)
                        h, w = k1.shape[-2:]
                        cy, cx = h // 2, w // 2
                        _save_kernel_patch(k1[idx, :, cy, cx], dbg_dir / f"k1_patch_{gt_path.stem}.png")
                        if k2 is not None:
                            _save_kernel_patch(k2[idx, :, cy, cx], dbg_dir / f"k2_patch_{gt_path.stem}.png")
                        alpha1 = torch.softmax(a1, dim=1)
                        for s in range(alpha1.shape[1]):
                            _save_gray_map(alpha1[idx, s : s + 1], dbg_dir / f"alpha1_s{s+1}_{gt_path.stem}.png")
                        if a2 is not None:
                            alpha2 = torch.softmax(a2, dim=1)
                            for s in range(alpha2.shape[1]):
                                _save_gray_map(alpha2[idx, s : s + 1], dbg_dir / f"alpha2_s{s+1}_{gt_path.stem}.png")

            if args.debug and debug_state["kpn"] and not debug_printed:
                task_embed = model.tam.task_embed(task_ids)
                for stage_idx, (kernels, alpha_logits) in enumerate(debug_state["kpn"], start=1):
                    k_stats = (kernels.min().item(), kernels.max().item(), kernels.mean().item())
                    a_stats = (alpha_logits.min().item(), alpha_logits.max().item(), alpha_logits.mean().item())
                    print(
                        f"[debug] stage{stage_idx} KPN in {tuple(debug_state['kpn_in'][stage_idx-1].shape)} "
                        f"kernel {tuple(kernels.shape)} alpha {tuple(alpha_logits.shape)} "
                        f"kernel(min/max/mean)={k_stats} alpha(min/max/mean)={a_stats}"
                    )
                if debug_state["tam"]:
                    for stage_idx, modulated in enumerate(debug_state["tam"], start=1):
                        t_stats = (modulated.min().item(), modulated.max().item(), modulated.mean().item())
                        print(
                            f"[debug] stage{stage_idx} TAM in kernel {tuple(debug_state['tam_in'][stage_idx-1][0].shape)} "
                            f"task_ids {tuple(debug_state['tam_in'][stage_idx-1][1].shape)} "
                            f"modulated {tuple(modulated.shape)} stats={t_stats}"
                        )
                print(f"[debug] task embedding shape {tuple(task_embed.shape)}")
                debug_printed = True

            if args.y_channel:
                outputs = _rgb_to_y(outputs)
                targets = _rgb_to_y(targets)

            psnr_batch = calc_psnr(outputs, targets)
            ssim_batch = calc_ssim(outputs, targets)
            psnr_vals.append(psnr_batch)
            ssim_vals.append(ssim_batch)
            for idx in range(outputs.size(0)):
                pair_records.append(
                    (
                        input_paths[idx],
                        gt_paths[idx],
                        int(task_ids[idx].item()),
                        float(psnr_batch[idx].item()),
                        float(ssim_batch[idx].item()),
                    )
                )

    psnr = torch.cat(psnr_vals).mean().item()
    ssim = torch.cat(ssim_vals).mean().item()

    ckpt_name = Path(args.checkpoint).name
    eval_pairs_txt = output_dir / f"eval_pairs_{ckpt_name}.txt"
    with open(eval_pairs_txt, "w", encoding="utf-8") as f:
        f.write(f"psnr: {psnr:.4f} dB\n")
        f.write(f"ssim: {ssim:.4f}\n")
        f.write(f"count: {len(pair_records)}\n")
        for inp_path, gt_path, task_id, psnr_val, ssim_val in pair_records:
            f.write(f"{inp_path} {gt_path} {task_id} {psnr_val:.4f} {ssim_val:.4f}\n")
    print(f"All eval pairs saved to: {eval_pairs_txt.absolute()}")

    print(f"PSNR: {psnr:.4f} dB")
    print(f"SSIM: {ssim:.4f}")

    if kpn_handle is not None:
        kpn_handle.remove()
    if tam_handle is not None:
        tam_handle.remove()


if __name__ == "__main__":
    main()
