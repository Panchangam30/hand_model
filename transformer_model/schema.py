"""Shared JSON contract for capture + training (no torch dependency)."""

from __future__ import annotations

FORMAT_TAG = "stroke_transformer_v1"

# Per-timestep features (row in `sequence`); order matches tensor columns in training.
FEATURE_NAMES: tuple[str, ...] = ("x", "y", "p", "tx", "ty", "new_stroke", "dt_ms")
