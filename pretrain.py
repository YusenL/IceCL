"""Alternating ASTA and NPCL updates on unlabeled windows."""

from itertools import chain
import math

import torch
from torch import Tensor, nn

from asta import ASTA, augmentation_terms
from model import IceCL, spectrum
from npcl import NegativePool, candidate_scores, contrastive_loss


class Pretrainer:
    """Construct after moving the model to its device. Use one pass per epoch."""

    def __init__(self, model: IceCL, batch_size: int = 128, lr: float = 1e-4,
                 mask_hidden: int = 16, alpha: float = 0.05, beta: float = 0.1,
                 temperature: float = 1.0):
        if batch_size < 2 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Check batch size and contrastive temperature.")
        self.model = model
        self.batch_size = batch_size
        self.alpha, self.beta, self.temperature = alpha, beta, temperature
        self.encoders = (model.temporal, model.spectral)
        self.augmenters = nn.ModuleList([
            ASTA(model.channels, mask_hidden) for _ in self.encoders
        ]).to(next(model.parameters()))
        self.m = (model.channels + 1) // 2
        capacity = 2 * batch_size
        self.pools = [NegativePool(capacity, max(1, capacity // 32)) for _ in self.encoders]
        self.asta_optimizer = torch.optim.Adam(self.augmenters.parameters(), lr=lr)
        parameters = chain(*(e.parameters() for e in self.encoders))
        self.encoder_optimizer = torch.optim.Adam(parameters, lr=lr)

    def start_epoch(self):
        for pool in self.pools:
            pool.reset()

    def _update_views(self, signals, phase):
        # Keep the input gradients through both encoders while updating ASTA.
        self.asta_optimizer.zero_grad(set_to_none=True)
        for e in self.encoders:
            e.eval().requires_grad_(False)
        try:
            losses = []
            for e, policy, signal, angle in zip(
                    self.encoders, self.augmenters, signals, (None, phase)):
                terms = augmentation_terms(e, signal, policy(signal), angle)
                losses.append(terms.total(self.alpha, self.beta))
            loss = sum(losses)
            loss.backward()
            self.asta_optimizer.step()
        finally:
            for e in self.encoders:
                e.train().requires_grad_(True)
        return loss.detach()

    def step(self, x: Tensor, ids: Tensor):
        """One full batch. The IDs identify windows across batches, never classes."""
        self.model.check_input(x)
        if len(x) != self.batch_size or ids.shape != (len(x),) or ids.dtype != torch.long:
            raise ValueError("Provide a full batch and one long integer ID per window.")
        if x.device != ids.device or ids.unique().numel() != len(x):
            raise ValueError("Provide distinct IDs on the input device.")
        # Both updates optimize model parameters only. Treat source windows as data.
        x = x.detach()
        self.augmenters.train()
        self.encoder_optimizer.zero_grad(set_to_none=True)
        magnitude, phase = spectrum(x)
        signals = (x, magnitude)
        aug = self._update_views(signals, phase)
        # Draw fresh hard masks using the updated transformation parameters.
        with torch.no_grad():
            time_view, freq_view = [p(s).augmented for p, s in zip(self.augmenters, signals)]
            scores, _ = candidate_scores(x, self.m)

        temporal, spectral = self.encoders
        pairs = (
            (temporal(x), temporal(time_view)),
            (spectral(magnitude, phase), spectral(freq_view, phase)),
        )
        losses = []
        for (z, positive), pool in zip(pairs, self.pools):
            pool.update(z, scores, ids)
            losses.append(contrastive_loss(z, positive, ids, pool, self.temperature))
        # Each loss is the sum in Section IV-D. Average over anchors for Adam.
        (sum(losses) / len(x)).backward()
        self.encoder_optimizer.step()
        return {"asta": aug.item(), "time": losses[0].item() / len(x),
                "spectral": losses[1].item() / len(x)}
