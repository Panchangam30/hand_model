"""Live animation of the model writing — actual ink, not raw numbers.

The full stroke sequence is sampled up-front (fast with a small AR model),
then animated step-by-step on a matplotlib canvas with pen-up/pen-down
behavior driven by the predicted `new_stroke` flag.

Usage:
    python -m transformer_model.visualize --ckpt out/model.pt --text "Hello"
    python -m transformer_model.visualize --ckpt out/model.pt --char a --temperature 0.7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from .generate import load_model, sample_full


def _generate_layout(model, stats, chars: list[str], temperature: float, max_len: int,
                     device, char_gap: float) -> tuple[list[dict], float]:
    """Sample each char and tag every step with an x_offset for the canvas layout.

    Spacing is width-aware: each glyph is placed so its left edge sits `char_gap`
    to the right of the previous glyph's right edge. This prevents wide letters
    (e, m, w) from overlapping their neighbours, which a fixed step can't avoid.
    """
    flat: list[dict] = []
    cursor = 0.0  # x where the next glyph's left edge should go
    for ch in chars:
        steps = sample_full(
            model, stats, ch,
            max_len=max_len, temperature=temperature, device=device,
        )
        # First step always begins a new stroke for this character.
        if steps:
            steps[0]["new_stroke"] = 1.0
        xs = [s["x"] for s in steps]
        min_x = min(xs) if xs else 0.0
        max_x = max(xs) if xs else 0.0
        # Shift this glyph so its leftmost point lands at the cursor.
        x_offset = cursor - min_x
        for s in steps:
            s["x_offset"] = x_offset
            flat.append(s)
        # Pen-up sentinel between characters so the next character starts a new stroke.
        flat.append({"sentinel": "char_break", "x_offset": x_offset})
        # Advance past this glyph's right edge plus the gap.
        cursor = x_offset + max_x + char_gap
    total_w = cursor
    return flat, total_w


def _moving_average(vals: list[float], window: int) -> list[float]:
    """Centered moving average; endpoints use a shrinking symmetric window."""
    n = len(vals)
    if window <= 1 or n == 0:
        return vals
    half = window // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = vals[lo:hi]
        out.append(sum(seg) / len(seg))
    return out


def _smooth_steps(steps: list[dict], window: int) -> list[dict]:
    """Smooth x/y within each contiguous stroke, never across pen-ups or char breaks.

    A stroke is a maximal run of drawing steps where only the first carries
    new_stroke>0.5; sentinels (char breaks) and new_stroke starts split runs.
    """
    if window <= 1:
        return steps

    def flush(run: list[dict]) -> None:
        if len(run) < 3:
            return
        xs = _moving_average([s["x"] for s in run], window)
        ys = _moving_average([s["y"] for s in run], window)
        for s, sx, sy in zip(run, xs, ys):
            s["x"], s["y"] = sx, sy

    run: list[dict] = []
    for s in steps:
        if s.get("sentinel") == "char_break":
            flush(run)
            run = []
            continue
        if s.get("new_stroke", 0.0) > 0.5 and run:
            flush(run)
            run = []
        run.append(s)
    flush(run)
    return steps


def _content_bounds(steps: list[dict]) -> tuple[float, float, float, float]:
    """(xlo, xhi, ylo, yhi) over all drawn points (with x_offset), ignoring sentinels."""
    xs = [s["x"] + s.get("x_offset", 0.0) for s in steps if "sentinel" not in s]
    ys = [s["y"] for s in steps if "sentinel" not in s]
    if not xs:
        return -0.5, 0.5, -0.5, 0.5
    return min(xs), max(xs), min(ys), max(ys)


def _setup_axes(ax, title: str, bounds: tuple[float, float, float, float], margin: float):
    xlo, xhi, ylo, yhi = bounds
    # Pad so strokes never touch the edge; give x a little extra breathing room.
    ax.set_xlim(xlo - margin - 0.1, xhi + margin + 0.1)
    ax.set_ylim(yhi + margin, ylo - margin)  # high→low inverts y (coords look upright)
    ax.set_aspect("equal")
    ax.set_facecolor("#faf9f6")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=14)


def animate(model, stats, chars: list[str], temperature: float, max_len: int,
            interval_ms: int, device, save_path: str | None,
            char_gap: float = 0.7, ink_color: str = "#111", line_width: float = 2.2,
            smooth: int = 1, margin: float = 0.2):
    print(f"sampling {len(chars)} character(s)…")
    steps, total_w = _generate_layout(model, stats, chars, temperature, max_len, device, char_gap)
    if smooth > 1:
        steps = _smooth_steps(steps, smooth)
        print(f"smoothed with window={smooth}")
    print(f"got {len(steps)} steps total")

    bounds = _content_bounds(steps)
    width = (bounds[1] - bounds[0]) + 2 * margin + 0.2
    height = (bounds[3] - bounds[2]) + 2 * margin
    # Size the window to the content's aspect ratio (so nothing is squashed).
    fig_w = max(5.0, min(20.0, 3.2 * width))
    fig_h = max(4.0, min(11.0, 3.2 * height))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("#faf9f6")
    _setup_axes(ax, "·".join(chars), bounds, margin)

    state = {
        "lines": [],          # list[Line2D]
        "cur": None,          # active Line2D (or None when pen is up)
        "cur_xs": [],
        "cur_ys": [],
    }

    def reset_pen():
        state["cur"] = None
        state["cur_xs"] = []
        state["cur_ys"] = []

    def update(i: int):
        s = steps[i]
        if s.get("sentinel") == "char_break":
            reset_pen()
            return state["lines"]
        x = s["x"] + s["x_offset"]
        y = s["y"]
        new_pen = s["new_stroke"] > 0.5 or state["cur"] is None
        width = line_width
        if new_pen:
            (line,) = ax.plot(
                [x], [y], color=ink_color, linewidth=width, solid_capstyle="round",
            )
            state["cur"] = line
            state["lines"].append(line)
            state["cur_xs"], state["cur_ys"] = [x], [y]
        else:
            state["cur_xs"].append(x)
            state["cur_ys"].append(y)
            state["cur"].set_data(state["cur_xs"], state["cur_ys"])
            state["cur"].set_linewidth(width)
        return state["lines"]

    ani = FuncAnimation(
        fig, update, frames=len(steps), interval=interval_ms,
        blit=False, repeat=False,
    )

    if save_path:
        fps = max(1, int(round(1000 / interval_ms)))
        ani.save(save_path, writer=PillowWriter(fps=fps))
        print(f"saved animation → {save_path}")
        plt.close(fig)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--char", default=None, help="single character, e.g. 'a'")
    ap.add_argument("--text", default=None, help="string of characters to write in sequence")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-len", type=int, default=300)
    ap.add_argument("--interval-ms", type=int, default=20)
    ap.add_argument("--char-gap", type=float, default=0.25,
                    help="whitespace gap between adjacent letters (edge-to-edge). "
                         "Raise for looser spacing, lower to tighten.")
    ap.add_argument("--line-width", type=float, default=2.2, help="fixed stroke width for rendering")
    ap.add_argument("--smooth", type=int, default=1,
                    help="moving-average window over x,y per stroke to reduce jitter "
                         "(1=off; try 3, 5, 7). Applied at render time only.")
    ap.add_argument("--margin", type=float, default=0.2,
                    help="padding around the strokes so letters don't get cut off "
                         "(default 0.2; raise for more whitespace)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save", default=None, help="optional .gif path to save instead of showing")
    args = ap.parse_args()

    if not args.char and not args.text:
        args.text = "Hello"
    chars = [args.char] if args.char else list(args.text)
    chars = [c for c in chars if c.strip()]
    if not chars:
        raise SystemExit("nothing to draw")

    device = torch.device(args.device)
    model, stats = load_model(Path(args.ckpt), device=device)
    animate(model, stats, chars, args.temperature, args.max_len,
            args.interval_ms, device, args.save, char_gap=args.char_gap,
            line_width=args.line_width, smooth=args.smooth, margin=args.margin)


if __name__ == "__main__":
    main()
