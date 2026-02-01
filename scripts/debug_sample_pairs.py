import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opir.data import PairedImageDataset, build_pairs_from_dataset
from opir.utils import set_seed


def _load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _resolve_dataset_root(cfg_root: str, repo_root: Path) -> str:
    root_path = Path(cfg_root)
    if root_path.exists():
        return str(root_path)

    parts = repo_root.parts
    if "alluxio" in parts:
        idx = parts.index("alluxio")
        base = Path(*parts[: idx + 1])
        candidate = base / "public" / "Image_Restoration" / "public_datasets"
        if candidate.exists():
            return str(candidate)

    return cfg_root


def _tensor_to_image(arr: np.ndarray) -> Image.Image:
    if arr.ndim != 3:
        raise ValueError(f"Expected CHW array, got shape {arr.shape}")
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr.transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr)


def _sample_indices(total: int, count: int, seed: int) -> Iterable[int]:
    if total <= count:
        return range(total)
    rng = np.random.RandomState(seed)
    return rng.choice(total, size=count, replace=False).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample training pairs and dump augmented crops.")
    parser.add_argument("--config", default="configs/opir_all_in_one.yaml", help="Path to config yaml")
    parser.add_argument("--dataset-root", default=None, help="Override dataset root")
    parser.add_argument("--num-samples", type=int, default=20, help="Number of pairs to sample")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (defaults to config seed)")
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable training augmentations (random crop/flip)",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/debug/input_images",
        help="Output directory for saved images",
    )
    parser.add_argument(
        "--table-path",
        default=None,
        help="Optional output table path (defaults to <out-dir>/pairs.tsv)",
    )
    args = parser.parse_args()

    cfg = _load_config(Path(args.config))
    seed = cfg.get("seed", 0) if args.seed is None else args.seed
    set_seed(seed)

    dataset_root = args.dataset_root or cfg["dataset_root"]
    dataset_root = _resolve_dataset_root(dataset_root, ROOT)
    cfg["dataset_root"] = dataset_root

    dataset_cfg = cfg.get("datasets", {})
    task_map = dataset_cfg.get("task_map", {"derain": 0, "desnow": 1, "dehaze": 2})
    tasks = ["derain", "desnow", "dehaze"]
    pairs = []
    for task in tasks:
        datasets = dataset_cfg.get("train", {}).get(task, [])
        if isinstance(datasets, str):
            datasets = [datasets]
        for dataset in datasets:
            pairs_temp = build_pairs_from_dataset(cfg["dataset_root"], dataset, split="train")
            pairs.extend([(inp, gt, task_map[task]) for inp, gt in pairs_temp])
    if not pairs:
        raise RuntimeError("No training pairs found. Check dataset_root or config filters.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = Path(args.table_path) if args.table_path else (out_dir / "pairs.tsv")

    dataset = PairedImageDataset(
        pairs,
        crop_size=cfg["train"]["crop_size"],
        augment=not args.no_augment,
    )

    indices = _sample_indices(len(dataset), args.num_samples, seed)
    rows: List[List[str]] = []
    for i, idx in enumerate(indices):
        sample = dataset[idx]
        inp = sample["input"].detach().cpu().numpy()
        gt = sample["gt"].detach().cpu().numpy()
        task_id = int(sample["task_id"].item())
        gt_path = str(sample["gt_path"])
        inp_path = str(sample["input_path"])

        inp_img = _tensor_to_image(inp)
        gt_img = _tensor_to_image(gt)

        inp_name = f"{i:03d}_task{task_id}_input.png"
        gt_name = f"{i:03d}_task{task_id}_gt.png"
        inp_img.save(out_dir / inp_name)
        gt_img.save(out_dir / gt_name)

        rows.append([str(task_id), gt_path, inp_path])
        print(
            f"{i:03d} task_id={task_id} input={inp_name} gt={gt_name} "
            f"input_path={inp_path} gt_path={gt_path}"
        )

    with open(table_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["task_id", "gt_path", "input_image_path"])
        writer.writerows(rows)
    print(f"table_path={table_path}")


if __name__ == "__main__":
    main()
