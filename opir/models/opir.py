from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kpn_unet import KPNUNet
from .tam import TaskAwareModule


class OPIR(nn.Module):
    def __init__(
        self,
        num_tasks: int = 3,
        task_embed_dim: int = 16,
        kpn_base_channels: int = 32,
        kpn_depth: int = 4,
        kernel_size: int = 3,
        scales: Tuple[int, ...] = (1, 2, 3),
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.scales = scales
        kernel_channels = kernel_size * kernel_size
        self.kpn = KPNUNet(
            in_channels=4,
            base_channels=kpn_base_channels,
            depth=kpn_depth,
            kernel_channels=kernel_channels,
            scale_channels=len(scales),
        )
        self.tam = TaskAwareModule(
            kernel_channels=kernel_channels,
            num_tasks=num_tasks,
            task_embed_dim=task_embed_dim,
            hidden_channels=64,
        )

    def forward(self, x: torch.Tensor, task_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        orig_h, orig_w = x.shape[-2:]
        x, pad = self._pad_to_multiple(x, multiple=2 ** self.kpn.depth)
        task_ids = task_ids.view(-1)

        zeros_um = torch.zeros((x.size(0), 1, x.size(2), x.size(3)), device=x.device, dtype=x.dtype)
        stage1, um1 = self._stage_forward(x, zeros_um, task_ids)
        stage2, um2 = self._stage_forward(stage1, um1, task_ids)

        stage1 = self._unpad(stage1, pad, orig_h, orig_w)
        stage2 = self._unpad(stage2, pad, orig_h, orig_w)
        um1 = self._unpad(um1, pad, orig_h, orig_w)
        um2 = self._unpad(um2, pad, orig_h, orig_w)

        return {"stage1": stage1, "stage2": stage2, "um1": um1, "um2": um2}

    def _stage_forward(self, img: torch.Tensor, um: torch.Tensor, task_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        kpn_in = torch.cat([img, um], dim=1)
        kernels, scale_logits = self.kpn(kpn_in)
        kernels = self.tam(kernels, task_ids)
        restored = self._multi_scale_filter(img, kernels, scale_logits)
        uncertainty = kernels.abs().mean(dim=1, keepdim=True)
        return restored, uncertainty

    def _multi_scale_filter(self, img: torch.Tensor, kernels: torch.Tensor, scale_logits: torch.Tensor) -> torch.Tensor:
        b, c, h, w = img.shape
        kernels = kernels.view(b, 1, self.kernel_size * self.kernel_size, h, w)
        weights = F.softmax(scale_logits, dim=1)
        outputs = []
        for scale in self.scales:
            patches = F.unfold(
                img,
                kernel_size=self.kernel_size,
                dilation=scale,
                padding=scale,
            )
            patches = patches.view(b, c, self.kernel_size * self.kernel_size, h, w)
            out = (patches * kernels).sum(dim=2)
            outputs.append(out)
        stacked = torch.stack(outputs, dim=1)
        weights = weights.unsqueeze(2)
        return (stacked * weights).sum(dim=1)

    def _pad_to_multiple(self, x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        h, w = x.shape[-2:]
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        pad = (0, pad_w, 0, pad_h)
        if pad_h == 0 and pad_w == 0:
            return x, pad
        return F.pad(x, pad, mode="reflect"), pad

    def _unpad(self, x: torch.Tensor, pad: Tuple[int, int, int, int], orig_h: int, orig_w: int) -> torch.Tensor:
        if pad == (0, 0, 0, 0):
            return x
        return x[..., :orig_h, :orig_w]
