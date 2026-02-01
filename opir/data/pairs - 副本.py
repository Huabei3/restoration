from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from opir.utils.io import filter_pairs, load_pairs, normalize_path, read_lines

# 添加有效的图片扩展名常量
VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.JPG', '.JPEG', '.PNG', '.BMP'}
# 需要排除的系统文件
EXCLUDE_FILES = {'Thumbs.db', '.DS_Store', '.gitignore', '.hidden'}

def _pair_dirs(input_dir: Path, gt_dir: Path) -> List[Tuple[str, str]]:
    if not input_dir.exists() or not gt_dir.exists():
        return []
        # 修改：过滤GT目录中的文件，只保留有效图片
    gt_map = {}
    for p in gt_dir.rglob("*"):
        if not p.is_file():
            continue
        # 过滤系统文件和非图片文件
        if p.name in EXCLUDE_FILES:
            continue
        if p.suffix not in VALID_IMAGE_EXTENSIONS:
            continue
        gt_map[p.stem] = p
    pairs = []
    for inp in input_dir.rglob("*"):
        if not inp.is_file():
            continue
        # 过滤系统文件和非图片文件
        if inp.name in EXCLUDE_FILES:
            continue
        if inp.suffix not in VALID_IMAGE_EXTENSIONS:
            continue
        stem = inp.stem
        gt = gt_map.get(stem)
        if gt is None and "_" in stem:
            gt = gt_map.get(stem.split("_")[0])
        if gt is None:
            continue
        pairs.append((str(inp), str(gt)))
    return pairs


def _load_txt_pairs(root: str, input_list: str, gt_list: str, filter_tokens: Optional[Iterable[str]] = None) -> List[Tuple[str, str]]:
    pairs = load_pairs(input_list, gt_list, root)
    pairs = filter_pairs(pairs, filter_tokens)
    return pairs


def _sample_pairs(pairs: List[Tuple[str, str]], count: Optional[int], seed: int) -> List[Tuple[str, str]]:
    if not count or len(pairs) <= count:
        return pairs
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(pairs))[:count]
    return [pairs[i] for i in indices]


def build_derain_pairs(root: str, split: str, datasets: Optional[List[str]] = None, max_pairs: Optional[int] = None, seed: int = 0) -> List[Tuple[str, str]]:
    root_path = Path(root)
    list_in = root_path / "derain" / ("rainy_train.txt" if split == "train" else "rainy_test.txt")
    list_gt = root_path / "derain" / ("gt_train.txt" if split == "train" else "gt_test.txt")
    pairs: List[Tuple[str, str]] = []
    if list_in.exists() and list_gt.exists():
        pairs = _load_txt_pairs(root, str(list_in), str(list_gt), datasets)
    else:
        for name in datasets or []:
            base = root_path / "derain" / name
            if (base / "training" / "rainy_image").exists():
                input_dir = base / "training" / "rainy_image" if split == "train" else base / "testing" / "rainy_image"
                gt_dir = base / "training" / "ground_truth" if split == "train" else base / "testing" / "ground_truth"
                pairs.extend(_pair_dirs(input_dir, gt_dir))
            elif (base / "input").exists() and (base / "target").exists():
                pairs.extend(_pair_dirs(base / "input", base / "target"))
            elif (base / "train" / "in").exists():
                input_dir = base / ("train" if split == "train" else "test1") / "in"
                gt_dir = base / ("train" if split == "train" else "test1") / "gt"
                pairs.extend(_pair_dirs(input_dir, gt_dir))
    pairs = _sample_pairs(pairs, max_pairs, seed)
    return pairs


def build_desnow_pairs(root: str, dataset: str, split: str, sample_counts: Optional[Dict[str, int]] = None, seed: int = 0) -> List[Tuple[str, str]]:
    root_path = Path(root)
    base = root_path / "desnow" / dataset
    if not base.exists():
        return []

    if dataset == "Snow100K":
        input_dir = base / ("train" if split == "train" else "test") / "snow"
        gt_dir = base / ("train" if split == "train" else "test") / "gt"
        pairs = _pair_dirs(input_dir, gt_dir)
        return pairs

    if (base / "gt.txt").exists() and (base / "snow.txt").exists():
        pairs = _load_txt_pairs(root, str(base / "snow.txt"), str(base / "gt.txt"))
    else:
        input_dir = base / ("Train" if split == "train" else "Test") / "Snow"
        gt_dir = base / ("Train" if split == "train" else "Test") / "GT"
        pairs = _pair_dirs(input_dir, gt_dir)

    key = f"{dataset}_{split}"
    if sample_counts and key in sample_counts:
        pairs = _sample_pairs(pairs, sample_counts[key], seed)
    return pairs


def build_dehaze_pairs(root: str, subset: str, split: str) -> List[Tuple[str, str]]:
    root_path = Path(root)
    base = root_path / "dehaze" / "RESIDE" / subset
    if not base.exists():
        return []
    if subset in ("OTS_BETA","ITS"):
        list_dir = base / ("train" if split == "train" else "val")
    else:
        list_dir = base / ("indoor" if split == "indoor" else "outdoor")

    if (list_dir / "hazy.txt").exists() and (list_dir / "gt.txt").exists():
        return _load_txt_pairs(root, str(list_dir / "hazy.txt"), str(list_dir / "gt.txt"))
    if subset in ("OTS_BETA"):
        list_dir=base
        hazy_subdir="haze"
        gt_subdir="clear"
    else:
        hazy_subdir="hazy"
        gt_subdir="gt"
    hazy_dir = list_dir / hazy_subdir
    gt_dir = list_dir / gt_subdir
    print("dehaze_dir_exist:")
    
    print(f"{hazy_dir.exists()} {hazy_dir}")
    print(f"{gt_dir.exists()} {gt_dir}")
    return _pair_dirs(hazy_dir, gt_dir)


def build_all_in_one_pairs(root: str, config: Dict, seed: int = 0) -> List[Tuple[str, str, int]]:
    task_map = config.get("task_map", {"derain": 0, "desnow": 1, "dehaze": 2})
    all_pairs: List[Tuple[str, str, int]] = []

    derain_cfg = config.get("derain", {})
    derain_pairs = build_derain_pairs(
        root,
        "train",
        datasets=derain_cfg.get("datasets"),
        max_pairs=derain_cfg.get("max_pairs"),
        seed=seed,
    )
    all_pairs.extend([(inp, gt, task_map["derain"]) for inp, gt in derain_pairs])

    desnow_cfg = config.get("desnow", {})
    sample_counts = desnow_cfg.get("sample_counts")
    for dataset in desnow_cfg.get("datasets", []):
        pairs = build_desnow_pairs(root, dataset, "train", sample_counts, seed=seed)
        all_pairs.extend([(inp, gt, task_map["desnow"]) for inp, gt in pairs])

    dehaze_cfg = config.get("dehaze", {})
    for subset in dehaze_cfg.get("subsets", []):
        pairs = build_dehaze_pairs(root, subset, "train")
        all_pairs.extend([(inp, gt, task_map["dehaze"]) for inp, gt in pairs])

    return all_pairs


def build_all_in_one_eval_pairs(root: str, config: Dict, seed: int = 0) -> List[Tuple[str, str, int]]:
    task_map = config.get("task_map", {"derain": 0, "desnow": 1, "dehaze": 2})
    all_pairs: List[Tuple[str, str, int]] = []

    eval_cfg = config.get("eval", {})

    derain_sets = eval_cfg.get("derain", [])
    if derain_sets:
        pairs = build_derain_pairs(root, "test", datasets=derain_sets, seed=seed)
        all_pairs.extend([(inp, gt, task_map["derain"]) for inp, gt in pairs])

    desnow_sets = eval_cfg.get("desnow", [])
    for dataset in desnow_sets:
        pairs = build_desnow_pairs(root, dataset, "test", seed=seed)
        all_pairs.extend([(inp, gt, task_map["desnow"]) for inp, gt in pairs])

    dehaze_eval = eval_cfg.get("dehaze", "SOTS-Outdoor")
    if dehaze_eval == "SOTS-Outdoor":
        pairs = build_dehaze_pairs(root, "SOTS", "outdoor")
    elif dehaze_eval == "SOTS-Indoor":
        pairs = build_dehaze_pairs(root, "SOTS", "indoor")
    else:
        pairs = []
    all_pairs.extend([(inp, gt, task_map["dehaze"]) for inp, gt in pairs])

    return all_pairs
