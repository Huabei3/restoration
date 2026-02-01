import torch
import torch.nn.functional as F


def edge_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    channels = pred.size(1)
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=pred.device)
    kernel = kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    pred_edges = F.conv2d(pred, kernel, padding=1, groups=channels)
    target_edges = F.conv2d(target, kernel, padding=1, groups=channels)
    diff = pred_edges - target_edges
    loss = torch.sqrt(diff * diff + eps * eps)
    return loss.mean()
