"""Temporal and spectral encoders, fusion and supervised prediction (Sections IV-D/E)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SCALES = (1, 2, 4, 8, 16, 32)


def spectrum(x: Tensor):
    """Input layout is [batch, time, channel]."""
    z = torch.fft.rfft(x, dim=1)
    return z.abs(), z.angle()


class _Encoder(nn.Module):
    def __init__(self, channels: int, hidden: int, width: int, embedding: int):
        super().__init__()
        if embedding < len(SCALES):
            raise ValueError("Each parallel convolution needs at least one output.")
        self.input_fc = nn.Linear(channels, hidden)
        size, extra = divmod(embedding, len(SCALES))
        self.parallel = nn.ModuleList([
            nn.Conv1d(width, size + int(i < extra), k)
            for i, k in enumerate(SCALES)
        ])

    def pool(self, x: Tensor) -> Tensor:
        # Left padding keeps the time axis aligned even for even-sized kernels.
        maps = [conv(F.pad(x, (k - 1, 0))) for k, conv in zip(SCALES, self.parallel)]
        return torch.cat(maps, dim=1).mean(dim=2)


class TemporalEncoder(_Encoder):
    def __init__(self, channels: int, hidden: int, embedding: int):
        super().__init__(channels, hidden, hidden, embedding)
        self.dilated = nn.ModuleList([
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=d, dilation=d)
            for d in SCALES
        ])

    def forward(self, x: Tensor) -> Tensor:
        h = self.input_fc(x).transpose(1, 2)
        for conv in self.dilated:
            h = h + conv(F.gelu(h))
        return self.pool(h)


class SpectralEncoder(_Encoder):
    def __init__(self, channels: int, steps: int, hidden: int, embedding: int):
        super().__init__(channels, hidden, channels, embedding)
        self.steps = steps
        self.bins = steps // 2 + 1
        if self.bins < 4:
            raise ValueError("The spectral encoder requires at least four FFT bins.")
        self.bands = nn.ModuleList([nn.Conv1d(hidden, channels, 1) for _ in range(4)])

    def reconstruct(self, magnitude: Tensor, phase: Tensor) -> Tensor:
        if magnitude.shape != phase.shape or magnitude.shape[1] != self.bins:
            raise ValueError("Magnitudes and source phases must have matching FFT bins.")
        h = self.input_fc(magnitude).transpose(1, 2)
        # At 32 steps, tensor_split assigns 5, 4, 4 and 4 bins, including DC.
        chunks = torch.tensor_split(h, 4, dim=2)
        filtered = torch.cat([conv(c) for conv, c in zip(self.bands, chunks)], dim=2)
        amplitudes = F.softplus(filtered.transpose(1, 2))
        z = torch.polar(amplitudes, phase)
        return torch.fft.irfft(z, n=self.steps, dim=1)

    def forward(self, magnitude: Tensor, phase: Tensor) -> Tensor:
        signal = self.reconstruct(magnitude, phase)
        return self.pool(signal.transpose(1, 2))


class IceCL(nn.Module):
    """The deployed network. The pretraining modules live in Pretrainer."""

    def __init__(self, channels: int = 26, steps: int = 32, hidden: int = 64,
                 embedding: int = 128, outputs: int = 1):
        super().__init__()
        if min(channels, hidden, outputs) < 1:
            raise ValueError("Channel, hidden and output counts must be positive.")
        self.channels, self.steps, self.outputs = channels, steps, outputs
        self.temporal = TemporalEncoder(channels, hidden, embedding)
        self.spectral = SpectralEncoder(channels, steps, hidden, embedding)
        self.head = nn.Sequential(
            nn.Linear(2 * embedding, 26), nn.ReLU(),
            nn.Linear(26, 13), nn.ReLU(),
            nn.Linear(13, outputs),
        )

    def check_input(self, x: Tensor):
        if x.ndim != 3 or x.shape[1:] != (self.steps, self.channels):
            raise ValueError(f"Expected [batch, {self.steps}, {self.channels}].")

    def encode(self, x: Tensor) -> Tensor:
        self.check_input(x)
        magnitude, phase = spectrum(x)
        return torch.cat([self.temporal(x), self.spectral(magnitude, phase)], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        """Return logits for numerically stable supervised losses."""
        return self.head(self.encode(x))

    def supervised_loss(self, x: Tensor, targets: Tensor) -> Tensor:
        logits = self(x)
        if self.outputs == 1:
            return F.binary_cross_entropy_with_logits(logits[:, 0], targets.reshape(-1).to(logits))
        return F.cross_entropy(logits, targets.reshape(-1).to(device=logits.device, dtype=torch.long))

    @torch.no_grad()
    def predict_proba(self, x: Tensor) -> Tensor:
        logits = self(x)
        return logits.sigmoid() if self.outputs == 1 else logits.softmax(dim=1)
