"""Adaptive spectral-temporal augmentation (Section IV-C)."""

from typing import NamedTuple

import torch
from torch import Tensor, nn


class View(NamedTuple):
    augmented: Tensor
    complement: Tensor
    transformed_complement: Tensor
    mask: Tensor


class ASTA(nn.Module):
    """One domain. The spectral instance receives magnitudes only."""

    def __init__(self, channels: int, hidden: int = 16):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(channels, hidden), nn.GELU())
        self.mask_factor = nn.Linear(hidden, channels)
        self.informative = nn.Linear(channels, channels)
        self.irrelevant = nn.Linear(channels, channels)

    def mask_logits(self, x: Tensor) -> Tensor:
        return self.mask_factor(self.embedding(x))

    def forward(self, x: Tensor) -> View:
        logits = self.mask_logits(x)
        if self.training:
            # The difference of two independent Gumbels has logistic noise.
            u = torch.empty_like(logits).uniform_(0.001, 0.999)
            logits = logits + torch.logit(u)  # relaxation temperature = 1
        relaxed = (1.05 * torch.sigmoid(logits) - 0.05).clamp(0.0, 1.0)
        hard = (relaxed >= 0.5).to(relaxed.dtype)
        mask = hard + (relaxed - relaxed.detach())  # straight-through gradient
        complement = (1.0 - mask) * x
        first = torch.sigmoid(self.informative(mask * x))
        second = torch.sigmoid(self.irrelevant(complement))
        return View(first + second, complement, second, mask)


class AugmentationTerms(NamedTuple):
    preservation: Tensor
    sparsity: Tensor
    diversity: Tensor

    def total(self, alpha: float, beta: float) -> Tensor:
        return self.preservation + alpha * self.sparsity + beta * self.diversity


def augmentation_terms(encoder: nn.Module, x: Tensor, view: View,
                       phase: Tensor = None) -> AugmentationTerms:
    """Share an encoder across the four views. Freeze its weights in the caller."""
    inputs = torch.cat([x, view.augmented, view.complement, view.transformed_complement])
    if phase is None:
        features = encoder(inputs)
    else:
        # torch.cat above packs four complete copies of the batch in order.
        features = encoder(inputs, phase.repeat(4, 1, 1))
    original, augmented, before, after = [v.mean(0) for v in features.chunk(4)]
    return AugmentationTerms(
        (original - augmented).square().sum(),
        view.mask.flatten(1).sum(1).mean(),  # count per window, retaining the STE
        -(before - after).square().sum(),
    )
