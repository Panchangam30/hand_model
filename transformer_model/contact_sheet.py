"""Contact sheet — sample every letter once and render them in a grid.

The reliable way to see which characters come out "out of shape": generate the
whole vocab at low temperature (shape, not noise) and lay them out as a grid so
you can eyeball all 62 at a glance and spot the bad ones.

Usage:
    python -m transformer_model.contact_sheet --ckpt out/model_mdn.pt --out out/sheet.png
    python -m transformer_model.contact_sheet --ckpt out/model_mdn.pt --temperature 0.0 --samples 1
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from .generate import load_model, sample_full
from .vocab import VOCAB_CHARS


def _draw(ax, steps: list[dict], title: str) -> None:
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.set_facecolor("#faf9f6")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if not steps:
        return
    xs_all = [s["x"] for s in steps]
    ys_all = [s["y"] for s in steps]
    m = 0.1
    ax.set_xlim(min(xs_all) - m, max(xs_all) + m)
    ax.set_ylim(max(ys_all) + m, min(ys_all) - m)  # invert y

    xs: list[float] = []
    ys: list[float] = []
    for i, s in enumerate(steps):
        if (s["new_stroke"] > 0.5 or i == 0) and xs:
            ax.plot(xs, ys, color="#111", linewidth=1.8, solid_capstyle="round")
            xs, ys = [], []
        xs.append(s["x"])
        ys.append(s["y"])
    if xs:
        ax.plot(xs, ys, color="#111", linewidth=1.8, solid_capstyle="round")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/model.pt")
    ap.add_argument("--out", default="out/contact_sheet.png")
    ap.add_argument("--temperature", type=float, default=0.2,
                    help="low = judge shape not noise (default 0.2)")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, stats = load_model(Path(args.ckpt), device=device)

    chars = list(VOCAB_CHARS)
    cols = args.cols
    rows = math.ceil(len(chars) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.5 * cols, 1.6 * rows))
    fig.patch.set_facecolor("#faf9f6")
    axes = axes.ravel()

    print(f"sampling {len(chars)} letters from {args.ckpt}…")
    for i, ch in enumerate(chars):
        steps = sample_full(
            model, stats, ch,
            max_len=args.max_len, temperature=args.temperature, device=device,
        )
        _draw(axes[i], steps, ch)
    for j in range(len(chars), len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{Path(args.ckpt).name}   temp={args.temperature}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved contact sheet → {out}")


if __name__ == "__main__":
    main()
