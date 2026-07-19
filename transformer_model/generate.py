"""Autoregressive sampling from a trained StrokeTransformer."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch

from .model import CONTINUOUS_IDX, NEW_STROKE_IDX, NUM_FEATURES, StrokeTransformer
from .stats import denormalize
from .vocab import char_to_id


def load_model(ckpt_path: Path | str, device: torch.device | str = "cpu") -> tuple[StrokeTransformer, dict]:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path.resolve()}\n"
            "Train first, then pass --ckpt to that file, e.g.\n"
            "  python -m transformer_model.train --data data/captured --out out/model.pt"
        )
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = StrokeTransformer(**cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["stats"]


def _sample_step(
    model: StrokeTransformer,
    history_norm: torch.Tensor,
    label: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, bool]:
    """Sample a single normalized [1, 1, 7] step + EOS flag."""
    dist = model.step_distribution(history_norm, label)
    mix_logits = dist["mix_logits"]  # [K]

    # Pick a mixture component. temperature<=0 -> deterministic argmax (judge
    # shape, no noise); otherwise sample, sharpened/softened by temperature.
    if temperature <= 1e-6:
        k = int(torch.argmax(mix_logits))
    else:
        probs = torch.softmax(mix_logits / temperature, dim=-1)
        k = int(torch.multinomial(probs, 1))

    mu = dist["mu"][k]                       # [6]
    std = dist["log_std"][k].exp() * temperature
    eps = torch.randn_like(mu)
    cont = mu + std * eps  # [6]

    new_p = torch.sigmoid(dist["new_logit"])
    new_s = (torch.rand_like(new_p) < new_p).float()
    eos_p = torch.sigmoid(dist["eos_logit"]).item()
    is_eos = torch.rand(1).item() < eos_p

    row = torch.zeros(1, 1, NUM_FEATURES, device=mu.device)
    for k, idx in enumerate(CONTINUOUS_IDX):
        row[0, 0, idx] = cont[k]
    row[0, 0, NEW_STROKE_IDX] = new_s
    return row, is_eos


@torch.no_grad()
def stream_sample(
    model: StrokeTransformer,
    stats: dict,
    char: str,
    max_len: int = 300,
    temperature: float = 1.0,
    device: torch.device | str = "cpu",
    force_first_new_stroke: bool = True,
) -> Iterator[dict]:
    """Yield each generated step as a dict with denormalized stroke fields.

    Yields {"x", "y", "p", "tx", "ty", "new_stroke", "dt_ms", "eos"} per step.
    """
    cid = char_to_id(char)
    if cid is None:
        raise ValueError(f"char {char!r} not in vocab")
    label = torch.tensor([cid], device=device)
    history = torch.zeros(1, 0, NUM_FEATURES, device=device)

    # When the model was trained on deltas, the network predicts (dx, dy); we
    # integrate them into an absolute pen position for the output coords. The
    # history fed back to the model stays in delta space (as sampled).
    use_deltas = getattr(model, "use_deltas", False)
    pos_x, pos_y = 0.0, 0.0

    for t in range(max_len):
        step_norm, is_eos = _sample_step(model, history, label, temperature)
        if t == 0 and force_first_new_stroke:
            step_norm[0, 0, NEW_STROKE_IDX] = 1.0
        history = torch.cat([history, step_norm], dim=1)

        denorm = denormalize(step_norm, stats)[0, 0]
        new_flag = float((denorm[NEW_STROKE_IDX] > 0.5).item())
        if use_deltas:
            pos_x += float(denorm[0])
            pos_y += float(denorm[1])
            coord_x, coord_y = pos_x, pos_y
        else:
            coord_x, coord_y = float(denorm[0]), float(denorm[1])
        out = {
            "x": coord_x,
            "y": coord_y,
            "p": float(denorm[2].clamp(0.0, 1.0)),
            "tx": float(denorm[3]),
            "ty": float(denorm[4]),
            "new_stroke": new_flag,
            "dt_ms": float(denorm[6].clamp_min(0.0)),
            "eos": is_eos,
        }
        yield out
        if is_eos:
            break


def sample_full(
    model: StrokeTransformer,
    stats: dict,
    char: str,
    **kwargs,
) -> list[dict]:
    return list(stream_sample(model, stats, char, **kwargs))
