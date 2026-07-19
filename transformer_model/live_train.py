"""Live GUI training — watch the model's handwriting evolve while it trains.

Opens a window that, every epoch, redraws the loss curve AND re-samples a set
of preview characters with the current weights, so you can literally watch the
strokes go from scribbles to letters instead of reading numbers off a log.

Usage:
    python -m transformer_model.live_train --data data/captured --out out/model.pt
    python -m transformer_model.live_train --data data/captured --preview hello
    python -m transformer_model.live_train --data data/captured --sample-every 2 --sample-temp 0.3

Everything else (data, model, loss, checkpointing) is identical to
`transformer_model.train`; this only adds the live visualization on top.
"""

from __future__ import annotations

import argparse
import math
import random
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings(
    "ignore",
    message=".*enable_nested_tensor.*norm_first.*",
    category=UserWarning,
)

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from torch.utils.data import DataLoader

from .dataset import StrokeJsonDataset, iter_json_files, load_sample_json
from .generate import sample_full
from .model import NEW_STROKE_IDX, StrokeTransformer
from .stats import compute_feature_stats, to_deltas
from .train import cosine_lr, evaluate, make_normalizing_collate, split_paths


def _draw_glyph(ax, steps: list[dict], title: str) -> None:
    """Draw one sampled character as ink, splitting strokes on new_stroke."""
    ax.clear()
    ax.set_title(title, fontsize=13)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0.6, -0.6)  # invert y so capture coords look upright
    ax.set_aspect("equal")
    ax.set_facecolor("#faf9f6")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    xs: list[float] = []
    ys: list[float] = []
    for i, s in enumerate(steps):
        new_pen = s["new_stroke"] > 0.5 or i == 0
        if new_pen and xs:
            ax.plot(xs, ys, color="#111", linewidth=2.0, solid_capstyle="round")
            xs, ys = [], []
        xs.append(s["x"])
        ys.append(s["y"])
    if xs:
        ax.plot(xs, ys, color="#111", linewidth=2.0, solid_capstyle="round")


def _sample_previews(
    model, stats, chars, temperature, max_len, device, sample_seed
):
    """Sample each preview char. Fix the RNG so epoch-to-epoch changes reflect
    the model getting better, not just different sampling noise."""
    model.eval()
    if sample_seed is not None:
        torch.manual_seed(sample_seed)
    out = []
    with torch.no_grad():
        for ch in chars:
            steps = sample_full(
                model, stats, ch,
                max_len=max_len, temperature=temperature, device=device,
            )
            out.append(steps)
    model.train()
    return out


def train_live(args):
    device = torch.device(args.device)
    data_root = Path(args.data)
    paths = list(iter_json_files(data_root))
    if not paths:
        raise SystemExit(f"No JSON files in {data_root}")
    print(f"Found {len(paths)} samples in {data_root}")

    train_paths, val_paths = split_paths(paths, args.val_frac, args.seed)
    print(f"train={len(train_paths)}  val={len(val_paths)}")

    transform = to_deltas if args.deltas else None
    train_ds = StrokeJsonDataset(train_paths, transform=transform)
    val_ds = StrokeJsonDataset(val_paths, transform=transform)

    train_seqs = [load_sample_json(p)["x"] for p in train_paths]
    if transform is not None:
        train_seqs = [transform(s) for s in train_seqs]
    stats = compute_feature_stats(train_seqs)

    collate = make_normalizing_collate(stats)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate, num_workers=args.num_workers, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate, num_workers=args.num_workers,
    )

    model = StrokeTransformer(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        dim_ff=args.dim_ff, dropout=args.dropout, max_len=args.max_len,
        n_mix=args.n_mix, use_deltas=args.deltas,
    ).to(device)
    print(f"model params: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    total_steps = max(1, args.epochs * max(1, len(train_loader)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preview_chars = [c for c in args.preview if c.strip()]

    # ---- GUI setup -------------------------------------------------------
    plt.ion()
    fig = plt.figure(figsize=(max(8, 1.6 * len(preview_chars) + 2), 7))
    fig.patch.set_facecolor("#faf9f6")
    gs = GridSpec(2, max(1, len(preview_chars)), figure=fig, height_ratios=[1.1, 1.0])
    ax_loss = fig.add_subplot(gs[0, :])
    glyph_axes = [fig.add_subplot(gs[1, i]) for i in range(len(preview_chars))]
    fig.suptitle("training…  (close window to stop early)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    stop_flag = {"stop": False}
    fig.canvas.mpl_connect("close_event", lambda _e: stop_flag.__setitem__("stop", True))

    train_hist: list[float] = []
    val_hist: list[float] = []
    best_val = float("inf")
    step = 0
    t0 = time.time()
    lr = args.lr

    for epoch in range(1, args.epochs + 1):
        if stop_flag["stop"]:
            print("window closed — stopping training.")
            break

        model.train()
        epoch_sum, n_batch = 0.0, 0
        for batch in train_loader:
            lr = cosine_lr(step, total_steps, args.lr)
            for g in optim.param_groups:
                g["lr"] = lr
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            m = batch["mask"].to(device)
            loss = model.compute_loss(x, y, m)["loss"]
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            epoch_sum += float(loss.detach())
            n_batch += 1
            step += 1

        train_loss = epoch_sum / max(1, n_batch)
        val = evaluate(model, val_loader, device)
        train_hist.append(train_loss)
        val_hist.append(val["loss"])
        elapsed = time.time() - t0
        print(
            f"epoch {epoch:3d}/{args.epochs}  lr={lr:.2e}  "
            f"train={train_loss:.4f}  val={val['loss']:.4f}  "
            f"(nll={val['nll']:.3f} new={val['new']:.3f} eos={val['eos']:.3f})  t={elapsed:.0f}s"
        )

        if val["loss"] < best_val:
            best_val = val["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "stats": {"mean": stats["mean"], "std": stats["std"]},
                    "config": {
                        "d_model": args.d_model, "n_layers": args.n_layers,
                        "n_heads": args.n_heads, "dim_ff": args.dim_ff,
                        "dropout": args.dropout, "max_len": args.max_len,
                        "n_mix": args.n_mix, "use_deltas": args.deltas,
                    },
                    "val_loss": best_val, "epoch": epoch,
                },
                out_path,
            )

        # ---- redraw ------------------------------------------------------
        do_sample = (epoch % max(1, args.sample_every) == 0) or epoch == args.epochs
        ax_loss.clear()
        epochs_x = range(1, len(train_hist) + 1)
        ax_loss.plot(epochs_x, train_hist, label="train", color="#2563eb", linewidth=1.6)
        ax_loss.plot(epochs_x, val_hist, label="val", color="#f97316", linewidth=1.6)
        ax_loss.set_xlabel("epoch")
        ax_loss.set_ylabel("loss")
        ax_loss.legend(loc="upper right")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.set_facecolor("#faf9f6")

        if do_sample and preview_chars:
            previews = _sample_previews(
                model, stats, preview_chars, args.sample_temp,
                args.sample_max_len, device, args.sample_seed,
            )
            for ax, ch, steps in zip(glyph_axes, preview_chars, previews):
                _draw_glyph(ax, steps, ch)

        fig.suptitle(
            f"epoch {epoch}/{args.epochs}   train={train_loss:.3f}  val={val['loss']:.3f}"
            f"   best={best_val:.3f}   (close window to stop)",
            fontsize=14,
        )
        fig.canvas.draw_idle()
        plt.pause(0.001)

    print(f"done. best val={best_val:.4f}  ckpt={out_path}")
    plt.ioff()
    if not stop_flag["stop"]:
        print("training finished — close the window to exit.")
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/captured")
    ap.add_argument("--out", default="out/model.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dim-ff", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--n-mix", type=int, default=1,
                    help="mixture components for the continuous head. 1=single "
                         "Gaussian (original). Try 20 to fix mode-averaging mush.")
    ap.add_argument("--deltas", action="store_true",
                    help="model per-step (dx,dy) instead of absolute positions "
                         "(reduces drift). Recommended together with --n-mix 20.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu"))
    # live-viz specific
    ap.add_argument("--preview", default="hello",
                    help="characters to sample & display live each epoch (default: hello)")
    ap.add_argument("--sample-every", type=int, default=1,
                    help="re-sample the preview glyphs every N epochs (default: 1)")
    ap.add_argument("--sample-temp", type=float, default=0.4,
                    help="temperature for preview sampling; low = judge shape not noise")
    ap.add_argument("--sample-max-len", type=int, default=140,
                    help="max steps per preview glyph (keep small for speed)")
    ap.add_argument("--sample-seed", type=int, default=1234,
                    help="fixed RNG for preview sampling so changes reflect the model, "
                         "not noise; set <0 to let it vary")
    args = ap.parse_args()
    if args.sample_seed < 0:
        args.sample_seed = None
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train_live(args)


if __name__ == "__main__":
    main()
