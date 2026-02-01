from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

KNOWN_PREFIXES = (
    "/determined/alluxio/public",
    "/alluxio/public",
)


def normalize_path(path: str, dataset_root: str) -> str:
    path = path.strip()
    if not path:
        return path
    if path.startswith("\\\\") or ":\\" in path:
        return path
    root_path = Path(dataset_root)
    for prefix in KNOWN_PREFIXES:
        if path.startswith(prefix):
            rel = path[len(prefix):].lstrip("/")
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


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return [line.strip() for line in handle if line.strip()]


def load_pairs(input_list: str, gt_list: str, dataset_root: str) -> List[tuple]:
    inputs = read_lines(input_list)
    gts = read_lines(gt_list)
    if len(inputs) != len(gts):
        raise ValueError(f"List length mismatch: {input_list}={len(inputs)}, {gt_list}={len(gts)}")
    pairs = []
    for inp, gt in zip(inputs, gts):
        pairs.append((normalize_path(inp, dataset_root), normalize_path(gt, dataset_root)))
    return pairs


def filter_pairs(pairs: Iterable[tuple], include_substrings: Optional[Iterable[str]] = None) -> List[tuple]:
    if not include_substrings:
        return list(pairs)
    includes = tuple(include_substrings)
    filtered = []
    for inp, gt in pairs:
        if any(token in inp for token in includes):
            filtered.append((inp, gt))
    return filtered


def sample_pairs(pairs: List[tuple], max_count: Optional[int], seed: int) -> List[tuple]:
    if not max_count or len(pairs) <= max_count:
        return pairs
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(pairs))[:max_count]
    return [pairs[i] for i in indices]

