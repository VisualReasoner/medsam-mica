from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class SparseAutoencoderLoss:
    reconstruction: torch.Tensor
    sparsity: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.reconstruction + self.sparsity


class TopKSparseAutoencoder(nn.Module):
    """A lightweight Top-K sparse autoencoder for activation feature discovery."""

    def __init__(self, input_dim: int, dictionary_size: int, topk: int = 32) -> None:
        super().__init__()
        if topk <= 0 or topk > dictionary_size:
            raise ValueError("topk must be in [1, dictionary_size].")
        self.input_dim = input_dim
        self.dictionary_size = dictionary_size
        self.topk = topk
        self.encoder = nn.Linear(input_dim, dictionary_size)
        self.decoder = nn.Linear(dictionary_size, input_dim, bias=False)

    def encode(self, hidden: torch.Tensor) -> torch.Tensor:
        flat = hidden.reshape(-1, hidden.shape[-1])
        activations = torch.relu(self.encoder(flat))
        if self.topk < self.dictionary_size:
            values, indices = torch.topk(activations, k=self.topk, dim=-1)
            sparse = torch.zeros_like(activations)
            sparse.scatter_(dim=-1, index=indices, src=values)
            activations = sparse
        return activations.reshape(*hidden.shape[:-1], self.dictionary_size)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        flat = latent.reshape(-1, latent.shape[-1])
        reconstruction = self.decoder(flat)
        return reconstruction.reshape(*latent.shape[:-1], self.input_dim)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(hidden)
        reconstruction = self.decode(latent)
        return reconstruction, latent

    def losses(self, hidden: torch.Tensor, reconstruction: torch.Tensor, latent: torch.Tensor, *, l1_weight: float = 1e-3) -> SparseAutoencoderLoss:
        recon_loss = torch.mean((reconstruction - hidden) ** 2)
        sparse_loss = l1_weight * torch.mean(torch.abs(latent))
        return SparseAutoencoderLoss(reconstruction=recon_loss, sparsity=sparse_loss)

    def fit_batch(
        self,
        hidden: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        *,
        l1_weight: float = 1e-3,
    ) -> SparseAutoencoderLoss:
        optimizer.zero_grad()
        reconstruction, latent = self(hidden)
        losses = self.losses(hidden, reconstruction, latent, l1_weight=l1_weight)
        losses.total.backward()
        optimizer.step()
        return losses
