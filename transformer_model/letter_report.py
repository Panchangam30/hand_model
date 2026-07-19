"""Per-letter fit report — rank characters by how well the model models them.

Runs every captured sample through the model and reports the average loss per
character class (lower = the model fits that letter better). The worst letters
are the ones that come out "out of shape" when generated, so this tells you
exactly where to focus instead of eyeballing.

Usage:
    python -m transformer_model.letter_report --ckpt out/model_mdn.pt
    python -m transformer_model.letter_report --ckpt out/model_mdn.pt --data data/captured
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import StrokeJsonDataset, iter_json_files, load_sample_json
from .generate import load_model
from .stats import to_deltas
from .train import make_normalizing_collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/model.pt")
    ap.add_argument("--data", default="data/captured")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = torch.device(args.device)
    model, stats = load_model(args.ckpt, device)
    use_deltas = getattr(model, "use_deltas", False)
    transform = to_deltas if use_deltas else None
    print(f"ckpt={args.ckpt}  n_mix={model.n_mix}  deltas={use_deltas}")

    paths = list(iter_json_files(Path(args.data)))
    by_char: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        by_char[load_sample_json(p)["char"]].append(p)

    collate = make_normalizing_collate(stats)
    rows = []
    model.eval()
    with torch.no_grad():
        for ch, plist in by_char.items():
            ds = StrokeJsonDataset(plist, transform=transform)
            loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate)
            tot: dict[str, float] = defaultdict(float)
            n = 0
            for b in loader:
                x, y, m = b["x"].to(device), b["y"].to(device), b["mask"].to(device)
                losses = model.compute_loss(x, y, m)
                bs = x.size(0)
                for k in ("loss", "nll", "new", "eos"):
                    tot[k] += float(losses[k]) * bs
                n += bs
            rows.append((ch, tot["loss"] / n, tot["nll"] / n, tot["new"] / n, tot["eos"] / n, n))

    rows.sort(key=lambda r: -r[1])  # worst (highest loss) first
    losses = [r[1] for r in rows]
    mean_loss = sum(losses) / len(losses)

    print(f"\nper-letter fit (worst first)   overall mean loss = {mean_loss:.3f}")
    print(f"{'char':>4} {'loss':>8} {'nll':>8} {'new':>7} {'eos':>7} {'n':>4}  flag")
    for ch, loss, nll, new, eos, n in rows:
        # flag letters notably worse than average
        flag = "  <-- weak" if loss > mean_loss + 0.15 else ""
        print(f"{ch!r:>4} {loss:8.3f} {nll:8.3f} {new:7.3f} {eos:7.3f} {n:4d}{flag}")

    weak = [r[0] for r in rows if r[1] > mean_loss + 0.15]
    print(f"\nweakest letters: {' '.join(repr(c) for c in weak) if weak else '(none clearly worse)'}")


if __name__ == "__main__":
    main()
