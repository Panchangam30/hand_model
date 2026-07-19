"""Per-feature normalization. The `new_stroke` flag is left unscaled."""

from __future__ import annotations

import torch

from .model import NEW_STROKE_IDX, NUM_FEATURES


def compute_feature_stats(sequences: list[torch.Tensor]) -> dict:
    """Mean / std over all timesteps in the training set."""
    nonempty = [s for s in sequences if s.numel() > 0]
    if not nonempty:
        return {
            "mean": torch.zeros(NUM_FEATURES),
            "std": torch.ones(NUM_FEATURES),
        }
    flat = torch.cat(nonempty, dim=0)
    mean = flat.mean(dim=0)
    std = flat.std(dim=0).clamp_min(1e-4)
    mean[NEW_STROKE_IDX] = 0.0
    std[NEW_STROKE_IDX] = 1.0
    return {"mean": mean, "std": std}


def to_deltas(x: torch.Tensor) -> torch.Tensor:
    """Convert absolute (x, y) columns to per-step deltas (dx, dy).

    Row 0 keeps the absolute first position (delta from origin), so a cumulative
    sum reconstructs the absolute path exactly. Other feature columns (pressure,
    tilt, dt, new_stroke) are left untouched.
    """
    if x.numel() == 0:
        return x
    out = x.clone()
    out[1:, 0:2] = x[1:, 0:2] - x[:-1, 0:2]
    return out


def normalize(x: torch.Tensor, stats: dict) -> torch.Tensor:
    return (x - stats["mean"].to(x.device)) / stats["std"].to(x.device)


def denormalize(x: torch.Tensor, stats: dict) -> torch.Tensor:
    return x * stats["std"].to(x.device) + stats["mean"].to(x.device)
