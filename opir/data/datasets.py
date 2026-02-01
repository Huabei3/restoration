from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import random_crop, random_flip, to_tensor, center_crop


class PairedImageDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        crop_size: int = 256,
        augment: bool = True,
    ) -> None:
        self.pairs = pairs
        self.crop_size = crop_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        inp_path, gt_path, task_id = self.pairs[idx]
        inp = Image.open(inp_path).convert("RGB")
        gt = Image.open(gt_path).convert("RGB")

        if self.augment:
            inp, gt = random_crop(inp, gt, self.crop_size)
            inp, gt = random_flip(inp, gt)
        else:
            inp, gt = center_crop(inp, gt, self.crop_size)  

        inp_tensor = torch.from_numpy(to_tensor(inp))
        gt_tensor = torch.from_numpy(to_tensor(gt))

        return {
            "input": inp_tensor,
            "gt": gt_tensor,
            "task_id": torch.tensor(task_id, dtype=torch.long),
            "input_path": inp_path,
            "gt_path": gt_path,
        }


def attach_task_id(pairs: List[Tuple[str, str]], task_id: int) -> List[Tuple[str, str, int]]:
    return [(inp, gt, task_id) for inp, gt in pairs]
