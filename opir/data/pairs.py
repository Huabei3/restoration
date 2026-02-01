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


def _load_pairs_from_lists(
    root: str,
    list_dir: Path,
    input_name: str,
    gt_name: str,
) -> Optional[List[Tuple[str, str]]]:
    input_list = list_dir / input_name
    gt_list = list_dir / gt_name
    if input_list.exists() and gt_list.exists():
        return _load_txt_pairs(root, str(input_list), str(gt_list))
    return None


def _load_pairs_from_split_lists(
    root: str,
    list_dir: Path,
    input_prefix: str,
    gt_prefix: str,
) -> Optional[List[Tuple[str, str]]]:
    input_lists = sorted(list_dir.glob(f"{input_prefix}*.txt"))
    gt_lists = sorted(list_dir.glob(f"{gt_prefix}*.txt"))
    if not input_lists or not gt_lists:
        return None
    gt_map = {gt.stem[len(gt_prefix):]: gt for gt in gt_lists}
    pairs: List[Tuple[str, str]] = []
    for input_list in input_lists:
        suffix = input_list.stem[len(input_prefix):]
        gt_list = gt_map.get(suffix)
        if gt_list is None:
            continue
        pairs.extend(_load_txt_pairs(root, str(input_list), str(gt_list)))
    return pairs or None


def _pair_by_replace(root_dir: Path, input_token: str, gt_token: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    if not root_dir.exists():
        return pairs
    for gt in root_dir.rglob("*"):
        if not gt.is_file():
            continue
        if gt.name in EXCLUDE_FILES or gt.suffix not in VALID_IMAGE_EXTENSIONS:
            continue
        if gt_token not in gt.name:
            continue
        inp = gt.with_name(gt.name.replace(gt_token, input_token))
        if inp.exists():
            pairs.append((str(inp), str(gt)))
    return pairs


def build_pairs_from_dataset(root: str, dataset: str, split: str = "train") -> List[Tuple[str, str]]:
    root_path = Path(root)
    name = dataset.strip()
    split = split.lower()

    # --- Derain datasets ---
    if name in {
        "Rain1400",
        "Rain13K",
        "Outdoor-Rain",
        "LHP-Rain",
        "GT-RAIN",
        "Rain100H",
        "Rain100L",
        "Test100",
        "Test1200",
    }:
        base = root_path / "derain" / name
        if not base.exists():
            # Fallback to global derain lists and filter by dataset token.
            list_dir = root_path / "derain"
            input_list = list_dir / ("rainy_train.txt" if split == "train" else "rainy_test.txt")
            gt_list = list_dir / ("gt_train.txt" if split == "train" else "gt_test.txt")
            if input_list.exists() and gt_list.exists():
                return _load_txt_pairs(root, str(input_list), str(gt_list), [name])
            return []

        if name == "Rain1400":
            split_dir = base / ("training" if split == "train" else "testing")
            pairs = _load_pairs_from_lists(root, split_dir, "rainy.txt", "gt.txt")
            if pairs is None:
                pairs = _pair_dirs(split_dir / "rainy_image", split_dir / "ground_truth")
            return pairs

        if name == "Rain13K":
            pairs = _load_pairs_from_lists(root, base, "rainy.txt", "gt.txt")
            if pairs is None:
                pairs = _pair_dirs(base / "input", base / "target")
            return pairs

        if name == "Outdoor-Rain":
            split_dir = base / ("train" if split == "train" else "test1")
            pairs = _load_pairs_from_lists(root, split_dir, "rainy.txt", "gt.txt")
            if pairs is None:
                pairs = _pair_dirs(split_dir / "in", split_dir / "gt")
            return pairs

        if name == "LHP-Rain":
            split_tag = "train" if split == "train" else "test"
            pairs = _load_pairs_from_lists(root, base, f"rainy_{split_tag}.txt", f"gt_{split_tag}.txt")
            if pairs is None:
                pairs = _pair_dirs(base / "input" / split_tag, base / "gt" / split_tag)
            return pairs

        if name == "GT-RAIN":
            split_tag = "train" if split == "train" else "test"
            split_dir = base / f"GT-RAIN_{split_tag}"
            if not split_dir.exists():
                return []
            pairs = _load_pairs_from_lists(root, split_dir, "rainy.txt", "gt.txt")
            if pairs is None:
                pairs = _load_pairs_from_split_lists(root, split_dir, "rainy_", "gt_")
            if pairs is None:
                pairs = _pair_by_replace(split_dir, "-R-", "-C-")
            return pairs

        # Rain100H / Rain100L / Test100 / Test1200
        pairs = _load_pairs_from_lists(root, base, "rainy.txt", "gt.txt")
        if pairs is None:
            pairs = _pair_dirs(base / "rainy", base / "norain")
        if not pairs:
            pairs = _pair_dirs(base / "input", base / "gt")
        return pairs

    # --- Desnow datasets ---
    if name in {"Snow100K", "SRRS", "CSD"}:
        base = root_path / "desnow" / name
        if not base.exists():
            return []

        if name == "Snow100K":
            split_dir = base / ("train" if split == "train" else "test")
            pairs = _load_pairs_from_lists(root, split_dir, "snow.txt", "gt.txt")
            if pairs is None:
                pairs = _pair_dirs(split_dir / "snow", split_dir / "gt")
            return pairs

        if name == "SRRS":
            pairs = _load_pairs_from_lists(root, base, "snow.txt", "gt.txt")
            if pairs is None:
                pairs = _pair_dirs(base / "hazy", base / "gt")
            return pairs

        if name == "CSD":
            split_dir = base / ("Train" if split == "train" else "Test")
            pairs = _load_pairs_from_lists(root, split_dir, "snow.txt", "gt.txt")
            if pairs is None:
                pairs = _pair_dirs(split_dir / "Snow", split_dir / "GT")
            return pairs

    # --- Dehaze datasets ---
    if name in {"OTS_BETA",  "SOTS-Outdoor", "SOTS-Indoor"}:
        reside_root = root_path / "dehaze" / "RESIDE"
        if name == "OTS_BETA":
            base = reside_root / "OTS_BETA"
            if not base.exists():
                return []
            pairs = _load_pairs_from_lists(root, base, "hazy.txt", "gt.txt")
            if pairs is None:
                pairs = _pair_dirs(base / "haze", base / "clear")
            return pairs


        # SOTS-Outdoor / SOTS-Indoor
        base = reside_root / "SOTS" / ("outdoor" if "Outdoor" in name else "indoor")
        if not base.exists():
            return []
        pairs = _load_pairs_from_lists(root, base, "hazy.txt", "gt.txt")
        if pairs is None:
            pairs = _pair_dirs(base / "hazy", base / "gt")
        return pairs

    raise ValueError(f"Unsupported dataset name: {dataset}")
