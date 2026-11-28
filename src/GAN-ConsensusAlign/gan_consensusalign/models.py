from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class EncoderAdapter(nn.Module):
    """Map one frozen encoder's native dimension into the shared latent dimension."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x.float()), dim=-1)


class DomainDiscriminator(nn.Module):
    """Predict which encoder produced a latent vector."""

    def __init__(self, latent_dim: int, num_domains: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim // 2, num_domains),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualLatentAdapter(nn.Module):
    """Identity-initialized residual map used by the cross-modal structural GAN."""

    def __init__(self, latent_dim: int, hidden_dim: int = 512, scale: float = 0.1):
        super().__init__()
        self.scale = float(scale)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float() + self.scale * self.net(x.float()), dim=-1)


class RelationDiscriminator(nn.Module):
    """Classify the modality from pairwise/triplet geometric descriptors."""

    def __init__(self, descriptor_dim: int = 5, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(descriptor_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, relations: torch.Tensor) -> torch.Tensor:
        return self.net(relations)
