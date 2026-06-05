from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .sparse_autoencoder import TopKSparseAutoencoder


class CausalRoutingAdapter(nn.Module):
    """Residual bottleneck adapter with optional external gating."""

    def __init__(self, hidden_dim: int, rank: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, rank)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(rank, hidden_dim)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self._gate: Optional[torch.Tensor] = None

    def set_gate(self, gate: torch.Tensor | float | None) -> None:
        if gate is None:
            self._gate = None
            return
        self._gate = torch.as_tensor(gate, dtype=torch.float32)

    def clear_gate(self) -> None:
        self._gate = None

    def _broadcast_gate(self, hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        gate = gate.to(hidden.device, hidden.dtype)
        while gate.ndim < hidden.ndim:
            gate = gate.unsqueeze(-1)
        return gate

    def forward(self, hidden: torch.Tensor, gate: torch.Tensor | float | None = None) -> torch.Tensor:
        update = self.up(self.dropout(self.act(self.down(self.norm(hidden)))))
        gate_tensor = gate
        if gate_tensor is None:
            gate_tensor = self._gate
        if gate_tensor is not None:
            update = update * self._broadcast_gate(hidden, torch.as_tensor(gate_tensor))
        return hidden + self.scale * update


class DynamicRoutingAdapter(nn.Module):
    """Stable-SAM-style dynamic routing adapter.

    Stable-SAM calibrates SAM mask attention with a learnable plugin and gates
    it based on prompt quality. This lightweight baseline follows that spirit:
    it predicts a per-sample gate from the current attention output and applies
    a residual bottleneck update only as much as the gate requests.
    """

    def __init__(self, hidden_dim: int, rank: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        self.adapter = CausalRoutingAdapter(hidden_dim=hidden_dim, rank=rank, dropout=dropout)
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, rank),
            nn.GELU(),
            nn.Linear(rank, 1),
            nn.Sigmoid(),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        pooled = hidden.mean(dim=1) if hidden.ndim == 3 else hidden.flatten(1, -2).mean(dim=1)
        gate = self.gate(pooled)
        return self.adapter(hidden, gate=gate)


class PromptDecoupledMaskHead(nn.Module):
    """DeSAM-style prompt-decoupled mask head.

    DeSAM keeps SAM's image/prompt encoders but decouples final mask generation
    from the original prompt-coupled decoder. This compact proxy consumes a
    frozen prompt-conditioned image-stream state and predicts the mask through a
    convolutional head, instead of SAM's hypernetwork mask-token head.
    """

    def __init__(self, hidden_dim: int = 256, width: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden_dim, width, kernel_size=3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.ConvTranspose2d(width, width // 2, kernel_size=2, stride=2),
            nn.GroupNorm(8, width // 2),
            nn.GELU(),
            nn.ConvTranspose2d(width // 2, width // 4, kernel_size=2, stride=2),
            nn.GroupNorm(8, width // 4),
            nn.GELU(),
            nn.Conv2d(width // 4, 1, kernel_size=1),
        )

    def _tokens_to_grid(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim == 4:
            return hidden
        if hidden.ndim != 3:
            raise ValueError(f"Expected token or grid activation, got shape {tuple(hidden.shape)}")
        b, n, c = hidden.shape
        side = int(n**0.5)
        if side * side != n:
            raise ValueError(f"Cannot reshape {n} tokens into a square grid")
        return hidden.transpose(1, 2).reshape(b, c, side, side)

    def forward(self, hidden: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        grid = self._tokens_to_grid(hidden)
        logits = self.net(grid)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class ResidualAdapterWrapper(nn.Module):
    """Wraps an existing module and applies a causal routing adapter to its output."""

    def __init__(self, base_module: nn.Module, adapter: CausalRoutingAdapter, output_index: int | None = None) -> None:
        super().__init__()
        self.base_module = base_module
        self.adapter = adapter
        self.output_index = output_index

    def forward(self, *args, **kwargs):
        output = self.base_module(*args, **kwargs)
        if self.output_index is None:
            return self.adapter(output)
        items = list(output)
        items[self.output_index] = self.adapter(items[self.output_index])
        return tuple(items)


@dataclass
class FeatureSteeringRule:
    feature_index: int
    strength: float


class FeatureSteerer(nn.Module):
    """Steers SAE-discovered features by adding a decoded latent delta."""

    def __init__(self, sae: TopKSparseAutoencoder, rules: Sequence[FeatureSteeringRule]) -> None:
        super().__init__()
        self.sae = sae
        self.rules = list(rules)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        latent = self.sae.encode(hidden)
        delta = torch.zeros_like(latent)
        for rule in self.rules:
            delta[..., rule.feature_index] += rule.strength
        return hidden + self.sae.decode(delta)
