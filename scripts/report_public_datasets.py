import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml

KNOWN_PREFIXES = (
    "/determined/alluxio/public",
    "/alluxio/public",
)


def _normalize_path(path: str, dataset_root: str) -> str:
    path = path.strip()
    if not path:
        return path
    if path.startswith("\\\\") or ":\\" in path:
        return path
    root_path = Path(dataset_root)
    for prefix in KNOWN_PREFIXES:
        if path.startswith(prefix):
            rel = path[len(prefix) :].lstrip("/")
            rel_path = Path(rel)
            root_posix = str(root_path).replace("\\", "/")
            if root_posix.endswith("Image_Restoration/public_datasets"):
                parts = rel_path.parts
                if len(parts) >= 2 and parts[0] == "Image_Restoration" and parts[1] == "public_datasets":
                    rel_path = Path(*parts[2:])
                    return str(root_path / rel_path)
                public_root = root_path.parent.parent
                return str(public_root / rel_path)
            return str(root_path / rel_path)
    if path.startswith("/"):
        return str(root_path / path.lstrip("/"))
    return str(root_path / path)


def _read_lines(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return [line.strip() for line in handle if line.strip()]


def _load_pairs(input_list: Path, gt_list: Path, dataset_root: str) -> List[Tuple[str, str]]:
    inputs = _read_lines(input_list)
    gts = _read_lines(gt_list)
    if len(inputs) != len(gts):
        raise ValueError(f"List length mismatch: {input_list}={len(inputs)}, {gt_list}={len(gts)}")
    pairs = []
    for inp, gt in zip(inputs, gts):
        pairs.append((_normalize_path(inp, dataset_root), _normalize_path(gt, dataset_root)))
    return pairs


def _load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _resolve_dataset_root(cfg_root: str, repo_root: Path) -> str:
    root_path = Path(cfg_root)
    try:
        if root_path.exists():
            return str(root_path)
    except OSError:
        pass

    parts = repo_root.parts
    if "alluxio" in parts:
        idx = parts.index("alluxio")
        base = Path(*parts[: idx + 1])
        candidate = base / "public" / "Image_Restoration" / "public_datasets"
        if candidate.exists():
            return str(candidate)

    return cfg_root


def _pair_dirs(input_dir: Path, gt_dir: Path) -> List[Tuple[str, str]]:
    if not input_dir.exists() or not gt_dir.exists():
        return []
    gt_map = {p.stem: p for p in gt_dir.rglob("*") if p.is_file()}
    pairs: List[Tuple[str, str]] = []
    for inp in input_dir.rglob("*"):
        if not inp.is_file():
            continue
        stem = inp.stem
        gt = gt_map.get(stem)
        if gt is None and "_" in stem:
            gt = gt_map.get(stem.split("_")[0])
        if gt is None:
            continue
        pairs.append((str(inp), str(gt)))
    return pairs


def _format_example(pairs: List[Tuple[str, str]]) -> str:
    if not pairs:
        return "N/A"
    inp, gt = pairs[0]
    return f"{inp} -> {gt}"


def _load_list_pairs(input_list: Path, gt_list: Path, dataset_root: str) -> List[Tuple[str, str]]:
    if input_list.exists() and gt_list.exists():
        return _load_pairs(input_list, gt_list, dataset_root)
    return []


def _filter_pairs_by_token(pairs: List[Tuple[str, str]], token: str) -> List[Tuple[str, str]]:
    return [pair for pair in pairs if token in pair[0]]


def _count_pairs(pairs: List[Tuple[str, str]]) -> int:
    return len(pairs)


def _write_section(handle, title: str) -> None:
    handle.write(f"\n## {title}\n\n")


def _write_kv(handle, key: str, value: str) -> None:
    handle.write(f"- {key}: {value}\n")


def _median(values: List[int]) -> int:
    if not values:
        return 0
    return int(np.median(values))


def _derain_report(root: Path, config: Dict, dataset_root: str, handle) -> None:
    derain_root = root / "derain"
    dataset_names = config.get("datasets", {}).get("derain", {}).get("datasets", [])
    _write_section(handle, "Derain")
    _write_kv(handle, "root", str(derain_root))

    train_pairs = _load_list_pairs(
        derain_root / "rainy_train.txt",
        derain_root / "gt_train.txt",
        dataset_root,
    )
    test_pairs = _load_list_pairs(
        derain_root / "rainy_test.txt",
        derain_root / "gt_test.txt",
        dataset_root,
    )

    if train_pairs or test_pairs:
        handle.write("\nDataset counts (from list files):\n\n")
        handle.write("| dataset | train_pairs | test_pairs | example |\n")
        handle.write("| --- | ---: | ---: | --- |\n")
        for name in dataset_names:
            train_filtered = _filter_pairs_by_token(train_pairs, name)
            test_filtered = _filter_pairs_by_token(test_pairs, name)
            example = _format_example(train_filtered or test_filtered)
            handle.write(
                f"| {name} | {len(train_filtered)} | {len(test_filtered)} | {example} |\n"
            )
    else:
        handle.write("\nDataset counts (from directory pairing):\n\n")
        handle.write("| dataset | train_pairs | test_pairs | example |\n")
        handle.write("| --- | ---: | ---: | --- |\n")
        for name in dataset_names:
            base = derain_root / name
            train_pairs = []
            test_pairs = []
            if (base / "training" / "rainy_image").exists():
                train_pairs = _pair_dirs(base / "training" / "rainy_image", base / "training" / "ground_truth")
                test_pairs = _pair_dirs(base / "testing" / "rainy_image", base / "testing" / "ground_truth")
            elif (base / "input").exists() and (base / "target").exists():
                train_pairs = _pair_dirs(base / "input", base / "target")
            elif (base / "train" / "in").exists():
                train_pairs = _pair_dirs(base / "train" / "in", base / "train" / "gt")
                test_pairs = _pair_dirs(base / "test1" / "in", base / "test1" / "gt")
            example = _format_example(train_pairs or test_pairs)
            handle.write(f"| {name} | {len(train_pairs)} | {len(test_pairs)} | {example} |\n")


def _desnow_report(root: Path, config: Dict, dataset_root: str, handle) -> None:
    desnow_root = root / "desnow"
    desnow_cfg = config.get("datasets", {}).get("desnow", {})
    dataset_names = desnow_cfg.get("datasets", [])
    sample_counts = desnow_cfg.get("sample_counts", {})

    _write_section(handle, "Desnow")
    _write_kv(handle, "root", str(desnow_root))
    handle.write("\nDataset counts:\n\n")
    handle.write("| dataset | train_pairs | test_pairs | total_pairs | example |\n")
    handle.write("| --- | ---: | ---: | ---: | --- |\n")

    list_train_pairs = _load_list_pairs(desnow_root / "snow_train.txt", desnow_root / "gt_train.txt", dataset_root)
    list_test_pairs = _load_list_pairs(desnow_root / "snow_test.txt", desnow_root / "gt_test.txt", dataset_root)

    for name in dataset_names:
        train_pairs: List[Tuple[str, str]] = []
        test_pairs: List[Tuple[str, str]] = []
        total_pairs: List[Tuple[str, str]] = []

        if list_train_pairs or list_test_pairs:
            train_pairs = _filter_pairs_by_token(list_train_pairs, name)
            test_pairs = _filter_pairs_by_token(list_test_pairs, name)
            total_pairs = train_pairs + test_pairs
        else:
            base = desnow_root / name
            list_pairs = _load_list_pairs(base / "snow.txt", base / "gt.txt", dataset_root)
            if list_pairs:
                total_pairs = list_pairs
                train_count = sample_counts.get(f"{name}_train")
                test_count = sample_counts.get(f"{name}_test")
                if train_count:
                    train_pairs = list_pairs[: min(train_count, len(list_pairs))]
                if test_count:
                    test_pairs = list_pairs[: min(test_count, len(list_pairs))]
            else:
                train_pairs = _pair_dirs(base / "Train" / "Snow", base / "Train" / "GT")
                test_pairs = _pair_dirs(base / "Test" / "Snow", base / "Test" / "GT")
                total_pairs = train_pairs + test_pairs

        example = _format_example(train_pairs or test_pairs or total_pairs)
        handle.write(
            f"| {name} | {len(train_pairs)} | {len(test_pairs)} | {len(total_pairs)} | {example} |\n"
        )

    if sample_counts:
        handle.write("\nSampling notes (from config sample_counts):\n\n")
        for key, value in sample_counts.items():
            handle.write(f"- {key}: {value}\n")


def _dehaze_report(root: Path, config: Dict, dataset_root: str, handle) -> None:
    dehaze_root = root / "dehaze" / "RESIDE"
    config_subsets = config.get("datasets", {}).get("dehaze", {}).get("subsets", [])
    subsets = list(config_subsets)
    for extra in ("ITS", "OTS_BETA"):
        if (dehaze_root / extra).exists() and extra not in subsets:
            subsets.append(extra)

    _write_section(handle, "Dehaze (RESIDE)")
    _write_kv(handle, "root", str(dehaze_root))
    _write_kv(handle, "config_subsets", ", ".join(config_subsets) if config_subsets else "N/A")
    handle.write("\nSubset counts:\n\n")
    handle.write("| subset | split | pairs | example |\n")
    handle.write("| --- | --- | ---: | --- |\n")

    its_train_pairs: List[Tuple[str, str]] = []

    for subset in subsets + ["SOTS"]:
        base = dehaze_root / subset
        if subset in ("ITS", "OTS_BETA"):
            train_dir = base / "train"
            val_dir = base / "val"
            train_pairs = _load_list_pairs(train_dir / "hazy.txt", train_dir / "gt.txt", dataset_root)
            val_pairs = _load_list_pairs(val_dir / "hazy.txt", val_dir / "gt.txt", dataset_root)

            if not train_pairs and (base / "hazy.txt").exists() and (base / "gt.txt").exists():
                train_pairs = _load_list_pairs(base / "hazy.txt", base / "gt.txt", dataset_root)
            if not train_pairs:
                haze_dir = base / "haze" if (base / "haze").exists() else base / "hazy"
                clear_dir = base / "clear" if (base / "clear").exists() else base / "gt"
                train_pairs = _pair_dirs(haze_dir, clear_dir)

            if subset == "ITS":
                its_train_pairs = train_pairs

            handle.write(
                f"| {subset} | train | {len(train_pairs)} | {_format_example(train_pairs)} |\n"
            )
            if val_dir.exists():
                handle.write(
                    f"| {subset} | val | {len(val_pairs)} | {_format_example(val_pairs)} |\n"
                )
        elif subset == "SOTS":
            for split in ("indoor", "outdoor"):
                list_dir = base / split
                pairs = _load_list_pairs(list_dir / "hazy.txt", list_dir / "gt.txt", dataset_root)
                if not pairs:
                    pairs = _pair_dirs(list_dir / "hazy", list_dir / "gt")
                handle.write(
                    f"| {subset} | {split} | {len(pairs)} | {_format_example(pairs)} |\n"
                )

    if its_train_pairs:
        gt_counts = Counter([gt for _, gt in its_train_pairs])
        values = list(gt_counts.values())
        if values:
            handle.write("\nOne-to-many example (ITS train):\n\n")
            handle.write(
                f"- unique_gt: {len(gt_counts)}\n"
                f"- hazy_total: {len(its_train_pairs)}\n"
                f"- hazy_per_gt_min: {min(values)}\n"
                f"- hazy_per_gt_median: {_median(values)}\n"
                f"- hazy_per_gt_max: {max(values)}\n"
            )


def _paper_report(handle) -> None:
    _write_section(handle, "Datasets used in 2601.10192v1 (paper)")
    handle.write(
        "- Task-aligned derain train: Rain1400, Rain13K, Outdoor-Rain, LHP-Rain, GT-RAIN "
        "(13,712 pairs noted in paper).\n"
    )
    handle.write(
        "- Task-aligned derain test: Rain100H, Rain100L, Test100, Test1200.\n"
    )
    handle.write(
        "- Task-aligned desnow train/test: Snow100K, SRRS, CSD (use official train/test splits or "
        "the dataset-provided lists).\n"
    )
    handle.write(
        "- Task-aligned dehaze train: RESIDE ITS (indoor) + OTS (outdoor). "
        "Test: SOTS (Indoor/Outdoor).\n"
    )
    handle.write(
        "- All-in-one train: combined derain + desnow + dehaze training sets above.\n"
    )
    handle.write(
        "- All-in-one eval (per paper): Test100 (derain), Snow100K (desnow), SOTS-Outdoor (dehaze).\n"
    )


def _one_to_many_code_note(handle) -> None:
    _write_section(handle, "How one-to-many pairs are handled in this repo")
    handle.write(
        "- Pairing logic: opir/data/pairs.py matches input filenames to GT by stem, and if the "
        "input stem contains an underscore, it falls back to the part before the underscore. "
        "This turns each hazy image into its own pair.\n"
    )
    handle.write(
        "- Implication: one GT with N hazy variants becomes N training pairs, not a single "
        "randomly selected hazy image.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Report dataset pairing and counts.")
    parser.add_argument(
        "--config",
        default="configs/opir_all_in_one.yaml",
        help="Path to config yaml",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Override dataset root",
    )
    parser.add_argument(
        "--out-path",
        default="outputs/debug/public_datasets_report.md",
        help="Output report path",
    )
    args = parser.parse_args()

    cfg = _load_config(Path(args.config))
    repo_root = Path(__file__).resolve().parents[1]

    dataset_root = args.dataset_root or cfg["dataset_root"]
    dataset_root = _resolve_dataset_root(dataset_root, repo_root)
    root_path = Path(dataset_root)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("# Public Datasets Pairing Report\n")
        handle.write(f"\n- dataset_root: {root_path}\n")
        if root_path.exists():
            top = [p.name for p in root_path.iterdir()]
            handle.write(f"- top_level_entries: {', '.join(sorted(top))}\n")

        _derain_report(root_path, cfg, dataset_root, handle)
        _desnow_report(root_path, cfg, dataset_root, handle)
        _dehaze_report(root_path, cfg, dataset_root, handle)
        _one_to_many_code_note(handle)
        _paper_report(handle)

    print(f"report_path={out_path}")


if __name__ == "__main__":
    main()
