from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# class TaskAwareModule(nn.Module):
#     def __init__(
#         self,
#         kernel_channels: int,
#         num_tasks: int,
#         task_embed_dim: int,
#         hidden_channels: int,
#     ) -> None:
#         super().__init__()
#         self.task_embed = nn.Embedding(num_tasks, task_embed_dim)
#         self.conv1 = nn.Conv2d(kernel_channels, hidden_channels, kernel_size=1)
#         self.conv2 = nn.Conv2d(hidden_channels, kernel_channels, kernel_size=1)
#         self.film = nn.Linear(task_embed_dim, hidden_channels * 2)

#     def forward(self, kernels: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
#         task_embed = self.task_embed(task_ids)
#         gamma_beta = self.film(task_embed)
#         gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
#         gamma = gamma.unsqueeze(-1).unsqueeze(-1)
#         beta = beta.unsqueeze(-1).unsqueeze(-1)

#         hidden = self.conv1(kernels)
#         hidden = hidden * (1.0 + gamma) + beta
#         hidden = F.relu(hidden, inplace=True)
#         modulation = torch.sigmoid(self.conv2(hidden)) * 2.0
#         return kernels * modulation

class TaskAwareModule(nn.Module):
    def __init__(
        self,
        kernel_channels: int,
        num_tasks: int,
        task_embed_dim: int = 16,
        hidden_channels: int = 64,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(num_tasks, task_embed_dim)
        input_channels = kernel_channels + task_embed_dim
        output_channels = kernel_channels
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, output_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, kernel: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        b, _, h, w = kernel.shape
        task_emb = self.embed(task_ids).view(b, -1, 1, 1).expand(-1, -1, h, w)
        # Concatenate task embedding with kernel along channel dimension.
        kernel_emb = torch.cat([kernel, task_emb], dim=1)
        mod = self.net(kernel_emb)
        return kernel * mod
