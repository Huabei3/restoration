from typing import Dict

import torch

from .charbonnier import charbonnier_loss
from .edge import edge_loss
from .frequency import frequency_loss


class OPIRLoss(torch.nn.Module):
    def __init__(self, edge_weight: float = 0.05, freq_weight: float = 0.1, eps: float = 1e-3) -> None:
        super().__init__()
        self.edge_weight = edge_weight
        self.freq_weight = freq_weight
        self.eps = eps

    def forward(self, outputs: Dict[str, torch.Tensor], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        total = torch.tensor(0.0, device=target.device)
        loss_dict = {}
        for key in ("stage1", "stage2"):
            if key not in outputs:
                continue
            pred = outputs[key]
            lc = charbonnier_loss(pred, target, eps=self.eps)
            le = edge_loss(pred, target, eps=self.eps)
            lf = frequency_loss(pred, target)
            loss = lc + self.edge_weight * le + self.freq_weight * lf
            loss_dict[f"{key}_charbonnier"] = lc
            loss_dict[f"{key}_edge"] = le
            loss_dict[f"{key}_freq"] = lf
            loss_dict[f"{key}_total"] = loss
            total = total + loss
        loss_dict["total"] = total
        return loss_dict
