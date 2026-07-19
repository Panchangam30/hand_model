"""Train the character-conditioned stroke transformer.

Usage:
    python -m transformer_model.train --data data/captured --out out/model.pt
    python -m transformer_model.train --data data/captured --out out/model.pt --plot out/curves.png
"""

from __future__ import annotations

import argparse
import math
import random
import time
import warnings
from pathlib import Path
from typing import Any

import torch

# TransformerEncoder: nested-tensor optimization is off when norm_first=True (our default).
# Safe to ignore; does not change numerics.
warnings.filterwarnings(
    "ignore",
    message=".*enable_nested_tensor.*norm_first.*",
    category=UserWarning,
)
from torch.utils.data import DataLoader, Subset

from .dataset import StrokeJsonDataset, collate_stroke_batch, iter_json_files, load_sample_json
from .model import StrokeTransformer
from .stats import compute_feature_stats, normalize, to_deltas


def split_paths(paths: list[Path], val_frac: float, seed: int) -> tuple[list[Path], list[Path]]:
    rng = random.Random(seed)
    shuffled = paths[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_frac))
    return shuffled[n_val:], shuffled[:n_val]


def make_normalizing_collate(stats: dict):
    def _collate(batch: list[dict]) -> dict:
        out = collate_stroke_batch(batch)
        if out["x"].numel():
            out["x"] = normalize(out["x"], stats)
        return out
    return _collate


def cosine_lr(step: int, total: int, base: float, warmup: int = 200, min_frac: float = 0.05) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def evaluate(model: StrokeTransformer, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    sums = {"loss": 0.0, "nll": 0.0, "new": 0.0, "eos": 0.0}
    n = 0
    with torch.no_grad():
        for batch in loader:
            x, y, m = batch["x"].to(device), batch["y"].to(device), batch["mask"].to(device)
            losses = model.compute_loss(x, y, m)
            for k in sums:
                sums[k] += float(losses[k]) * x.size(0)
            n += x.size(0)
    model.train()
    return {k: v / max(1, n) for k, v in sums.items()}


def _save_training_plot(path: Path, history: dict[str, list[Any]]) -> None:
    """Save loss curves (call every epoch if --plot is set)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit("Plotting requires matplotlib: pip install matplotlib") from e

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fig.suptitle("Training curves")

    ax1.plot(epochs, history["train_loss"], label="train loss", color="C0", linewidth=1.5)
    ax1.plot(epochs, history["val_loss"], label="val loss", color="C1", linewidth=1.5)
    ax1.set_ylabel("loss")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_nll"], label="val nll", color="C2", linewidth=1.2)
    ax2.plot(epochs, history["val_new"], label="val new_stroke", color="C3", linewidth=1.2)
    ax2.plot(epochs, history["val_eos"], label="val eos", color="C4", linewidth=1.2)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val components")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train(args):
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

    # Compute normalization stats on training split only (on the same feature
    # representation the model sees, i.e. deltas if --deltas is set).
    train_seqs = [load_sample_json(p)["x"] for p in train_paths]
    if transform is not None:
        train_seqs = [transform(s) for s in train_seqs]
    stats = compute_feature_stats(train_seqs)
    print(f"feature mean={stats['mean'].tolist()}")
    print(f"feature std= {stats['std'].tolist()}")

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
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dim_ff=args.dim_ff,
        dropout=args.dropout,
        max_len=args.max_len,
        n_mix=args.n_mix,
        use_deltas=args.deltas,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f} M")

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    total_steps = max(1, args.epochs * max(1, len(train_loader)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    step = 0
    t0 = time.time()
    history: dict[str, list[Any]] = {
        "train_loss": [],
        "val_loss": [],
        "val_nll": [],
        "val_new": [],
        "val_eos": [],
    }

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_sum = 0.0
        n_batch = 0
        for batch in train_loader:
            lr = cosine_lr(step, total_steps, args.lr)
            for g in optim.param_groups:
                g["lr"] = lr
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            m = batch["mask"].to(device)
            losses = model.compute_loss(x, y, m)
            loss = losses["loss"]
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            epoch_sum += float(loss.detach())
            n_batch += 1
            step += 1

        train_loss = epoch_sum / max(1, n_batch)
        val = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        print(
            f"epoch {epoch:3d}/{args.epochs}  lr={lr:.2e}  "
            f"train={train_loss:.4f}  val={val['loss']:.4f}  "
            f"(nll={val['nll']:.3f}  new={val['new']:.3f}  eos={val['eos']:.3f})  "
            f"t={elapsed:.0f}s"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_nll"].append(val["nll"])
        history["val_new"].append(val["new"])
        history["val_eos"].append(val["eos"])

        if args.plot and (epoch % max(1, args.plot_every) == 0 or epoch == args.epochs):
            _save_training_plot(Path(args.plot), history)

        if val["loss"] < best_val:
            best_val = val["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "stats": {"mean": stats["mean"], "std": stats["std"]},
                    "config": {
                        "d_model": args.d_model,
                        "n_layers": args.n_layers,
                        "n_heads": args.n_heads,
                        "dim_ff": args.dim_ff,
                        "dropout": args.dropout,
                        "max_len": args.max_len,
                        "n_mix": args.n_mix,
                        "use_deltas": args.deltas,
                    },
                    "val_loss": best_val,
                    "epoch": epoch,
                },
                out_path,
            )
            print(f"  ↳ saved best to {out_path}  (val={best_val:.4f})")

    print(f"done. best val={best_val:.4f}  ckpt={out_path}")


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
    ap.add_argument(
        "--plot",
        default=None,
        metavar="PATH",
        help="save loss curves PNG here; updated every --plot-every epochs (needs matplotlib)",
    )
    ap.add_argument(
        "--plot-every",
        type=int,
        default=1,
        help="when --plot is set, refresh the PNG every N epochs (default: 1)",
    )
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train(args)


if __name__ == "__main__":
    main()
