import torch


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    loss = torch.sqrt(diff * diff + eps * eps)
    return loss.mean()
