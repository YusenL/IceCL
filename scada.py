"""Windowing and label selection for the 26-channel SCADA protocol."""

import torch
from torch import Tensor


SCADA_COLUMNS = (
    "wind_speed", "generator_speed", "active_power", "wind_direction",
    "mean_wind_direction", "yaw_position", "yaw_speed",
    "blade_1_pitch_angle", "blade_2_pitch_angle", "blade_3_pitch_angle",
    "blade_1_pitch_rate", "blade_2_pitch_rate", "blade_3_pitch_rate",
    "blade_1_pitch_motor_temperature", "blade_2_pitch_motor_temperature",
    "blade_3_pitch_motor_temperature", "acceleration_x", "acceleration_y",
    "ambient_temperature", "nacelle_temperature", "blade_1_ng5_temperature",
    "blade_2_ng5_temperature", "blade_3_ng5_temperature",
    "blade_1_charger_dc", "blade_2_charger_dc", "blade_3_charger_dc",
)


def _check_labels(labels: Tensor) -> None:
    if labels.ndim != 1 or not labels.numel() or labels.is_complex():
        raise ValueError("Expected a nonempty vector of binary labels.")
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError("SCADA labels must be 0 or 1.")


def _event_boundary(icing: Tensor, cut: int) -> int:
    """Move a cut inside a continuous icing event to its nearest edge."""
    if not (icing[cut - 1] and icing[cut]):
        return cut
    before = torch.where(~icing[:cut])[0]
    after = torch.where(~icing[cut:])[0]
    start = int(before[-1]) + 1 if before.numel() else 0
    stop = cut + int(after[0]) if after.numel() else len(icing)
    return start if cut - start <= stop - cut else stop


def prepare_scada(
    values: Tensor, labels: Tensor, window: int = 32, stride: int = 16, guard: int = 32,
) -> dict[str, tuple[Tensor, Tensor]]:
    """Build chronological train, val and test windows for one turbine.

    Supply finite, retained rows [N, 26] in SCADA_COLUMNS order and binary
    record labels [N] at the nominal 7 s interval. No values are imputed.
    The archived protocol scales each channel over all retained records.
    This uses future extrema. For prospective use, fit on training rows only.
    Each split contains [windows, steps, channels] and [windows] float32 tensors.
    """
    _check_labels(labels)
    if values.shape != (len(labels), len(SCADA_COLUMNS)) or values.device != labels.device:
        raise ValueError("Expected aligned [N, 26] values and [N] labels on one device.")
    if any(type(v) is not int for v in (window, stride, guard)):
        raise ValueError("Window, stride and guard must be integers.")
    if min(window, stride) < 1 or guard < 0:
        raise ValueError("Window and stride must be positive integers and guard nonnegative.")
    n = len(labels)
    if n < 3 * window + 4 * guard:
        raise ValueError("Insufficient records for three guarded splits.")
    if values.is_complex() or not torch.isfinite(values).all():
        raise ValueError("SCADA measurements must be real and finite.")

    x = values if values.dtype == torch.float64 else values.float()
    low, high = x.amin(dim=0), x.amax(dim=0)
    scaled = ((x - low) / torch.where(high > low, high - low, 1.0)).float()
    icing = labels.bool()
    first = _event_boundary(icing, int(n * 0.60))
    second = _event_boundary(icing, int(n * 0.80))
    bounds = {
        "train": (0, first - guard),
        "val": (first + guard, second - guard),
        "test": (second + guard, n),
    }
    splits = {}
    for name, (start, stop) in bounds.items():
        if stop - start < window:
            raise ValueError(f"No complete {name} window after event and boundary guards.")
        windows = scaled[start:stop].unfold(0, window, stride).transpose(1, 2)
        targets = icing[start:stop].unfold(0, window, stride).any(dim=1)
        splits[name] = windows.contiguous(), targets.float()
    return splits


def stratified_indices(labels: Tensor, fraction: float, seed: int = 0) -> Tensor:
    """Sample a fraction in (0, 1] of training windows without replacement.

    Keep one example from each available class at very small budgets.
    """
    _check_labels(labels)
    if not 0 < fraction <= 1:
        raise ValueError("The labeled fraction must be in (0, 1].")
    generator = torch.Generator().manual_seed(seed)
    normal, icing = (torch.where(labels == cls)[0] for cls in (0, 1))
    min_normal, min_icing = min(1, len(normal)), min(1, len(icing))
    total = max(min_normal + min_icing, int(len(labels) * fraction))
    lower = max(min_icing, total - len(normal))
    upper = min(len(icing), total - min_normal)
    positives = min(upper, max(lower, round(total * len(icing) / len(labels))))

    def shuffle(indices: Tensor) -> Tensor:
        order = torch.randperm(len(indices), generator=generator, device="cpu")
        return indices[order.to(indices.device)]

    return shuffle(torch.cat((shuffle(icing)[:positives], shuffle(normal)[:total - positives])))
