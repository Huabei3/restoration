import random
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps


def _pad_if_needed(img: Image.Image, crop_size: int) -> Image.Image:
    w, h = img.size
    pad_w = max(0, crop_size - w)
    pad_h = max(0, crop_size - h)
    if pad_w == 0 and pad_h == 0:
        return img
    padding = (0, 0, pad_w, pad_h)
    return ImageOps.expand(img, border=padding, fill=0)

def center_crop(inp: Image.Image, gt: Image.Image, crop_size: int) -> Tuple[Image.Image, Image.Image]:
    inp = _pad_if_needed(inp, crop_size)
    gt = _pad_if_needed(gt, crop_size)
    w, h = inp.size
    x = max(0, (w - crop_size) // 2)
    y = max(0, (h - crop_size) // 2)
    return inp.crop((x, y, x + crop_size, y + crop_size)), gt.crop((x, y, x + crop_size, y + crop_size))


def random_crop(inp: Image.Image, gt: Image.Image, crop_size: int) -> Tuple[Image.Image, Image.Image]:
    w, h = inp.size
    if w < crop_size or h < crop_size:
        pad_w = max(0, crop_size - w)
        pad_h = max(0, crop_size - h)
        inp = ImageOps.expand(inp, border=(0, 0, pad_w, pad_h), fill=0)
        gt = ImageOps.expand(gt, border=(0, 0, pad_w, pad_h), fill=0)
        w, h = inp.size
    x = random.randint(0, w - crop_size)
    y = random.randint(0, h - crop_size)
    return inp.crop((x, y, x + crop_size, y + crop_size)), gt.crop((x, y, x + crop_size, y + crop_size))


def random_flip(inp: Image.Image, gt: Image.Image) -> Tuple[Image.Image, Image.Image]:
    if random.random() < 0.5:
        inp = inp.transpose(Image.FLIP_LEFT_RIGHT)
        gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        inp = inp.transpose(Image.FLIP_TOP_BOTTOM)
        gt = gt.transpose(Image.FLIP_TOP_BOTTOM)
    return inp, gt


def to_tensor(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)
    return arr.transpose(2, 0, 1)
