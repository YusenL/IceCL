"""CV-guided negative pool and one-branch InfoNCE (Section IV-D)."""

import math
from typing import Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


@torch.no_grad()
def candidate_scores(x: Tensor, m: int) -> Tuple[Tensor, Tensor]:
    """Score scaled windows [batch, time, channels] using the m highest-CV channels."""
    if x.ndim != 3 or not x.numel() or not 1 <= m <= x.size(2):
        raise ValueError("Expected nonempty [B, T, C] windows and 1 <= m <= C")
    if x.dtype in (torch.half, torch.bfloat16):
        x = x.float()
    cv = x.std(dim=(0, 1), unbiased=False) / (x.mean(dim=(0, 1)) + 1e-8)
    channels = torch.argsort(cv, descending=True, stable=True)[:m]
    # Use the per-window channel means only for candidate scoring.
    features = F.normalize(x.mean(dim=1)[:, channels], dim=1)
    similarity = features @ features.T
    similarity.fill_diagonal_(0)
    return similarity.sum(dim=1), channels


class NegativePool:
    """One pool per encoder. Store full-channel embeddings and their admission scores."""

    def __init__(self, capacity: int, k: int):
        if capacity < 1 or k < 1:
            raise ValueError("capacity and k must be positive")
        self.capacity = capacity
        self.k = k
        self.reset()

    def reset(self) -> None:
        self.keys = self.scores = self.ids = None

    def __len__(self) -> int:
        return 0 if self.ids is None else self.ids.numel()

    @torch.no_grad()
    def update(self, z: Tensor, scores: Tensor, ids: Tensor) -> None:
        """Admit up to k candidates before computing the loss. Use persistent window IDs."""
        if z.ndim != 2 or scores.shape != (len(z),) or ids.shape != scores.shape:
            raise ValueError("Expected embeddings [B, H], scores [B] and IDs [B]")
        if ids.dtype != torch.long:
            raise TypeError("Window IDs must be torch.long")
        candidates = torch.argsort(scores, stable=True)[:self.k]
        keys, values, windows = z[candidates], scores[candidates], ids[candidates]
        if len(self):
            keys = torch.cat((self.keys, keys))
            values = torch.cat((self.scores, values))
            windows = torch.cat((self.ids, windows))
        # Vectorized Algorithm 1. Old entries precede new ones on ties, so a
        # candidate displaces a stored maximum only for a strictly lower score.
        keep = torch.argsort(values, stable=True)[:self.capacity]
        self.keys, self.scores, self.ids = keys[keep], values[keep], windows[keep]


def contrastive_loss(
    z: Tensor, positive: Tensor, ids: Tensor, pool: NegativePool, temperature: float = 1.0
) -> Tensor:
    """Sum the per-anchor losses over augmented batch keys and stored original keys."""
    if z.ndim != 2 or z.shape != positive.shape or ids.shape != (len(z),):
        raise ValueError("Expected paired embeddings [B, H] and IDs [B]")
    if ids.dtype != torch.long:
        raise TypeError("Window IDs must be torch.long")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    anchors = F.normalize(z, dim=1)
    logits = anchors @ F.normalize(positive, dim=1).T
    # Only the diagonal is the positive, even if a window is sampled twice.
    duplicate = ids[:, None] == ids[None, :]
    duplicate.fill_diagonal_(False)
    logits = logits.masked_fill(duplicate, -torch.inf)
    if len(pool):
        similarities = anchors @ F.normalize(pool.keys, dim=1).T
        negatives = similarities.masked_fill(ids[:, None] == pool.ids[None, :], -torch.inf)
        logits = torch.cat((logits, negatives), dim=1)
    target = torch.arange(len(z), device=z.device)
    return F.cross_entropy(logits / temperature, target, reduction="sum")
