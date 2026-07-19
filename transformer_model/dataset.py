"""Load `stroke_transformer_v1` JSON files into tensors for training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterator

import torch
from torch.utils.data import Dataset

from .schema import FEATURE_NAMES


class StrokeJsonDataset(Dataset):
    """Each file: one character sample, variable-length sequence [T, 7].

    `transform` (if given) is applied to each sample's feature tensor `x`,
    e.g. `stats.to_deltas` to train on per-step (dx, dy) instead of positions.
    """

    def __init__(
        self,
        paths: list[Path | str],
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        self.paths = [Path(p) for p in paths]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        sample = load_sample_json(self.paths[i])
        if self.transform is not None:
            sample["x"] = self.transform(sample["x"])
        return sample


def load_sample_json(path: Path | str) -> dict:
    path = Path(path)
    raw = json.loads(path.read_text())
    if raw.get("format") != "stroke_transformer_v1":
        raise ValueError(f"Expected stroke_transformer_v1, got {raw.get('format')!r} in {path}")
    seq = raw["sequence"]
    label = raw["label"]
    t = len(seq)
    if t == 0:
        x = torch.zeros(0, len(FEATURE_NAMES))
    else:
        x = torch.tensor(seq, dtype=torch.float32)
    y = torch.tensor(label["class_id"], dtype=torch.long)
    return {"x": x, "y": y, "path": str(path), "char": label["char"]}


def iter_json_files(root: Path | str, pattern: str = "*.json") -> Iterator[Path]:
    root = Path(root)
    if root.is_dir():
        yield from sorted(root.rglob(pattern))


def collate_stroke_batch(batch: list[dict]) -> dict:
    """Pad variable-length sequences for DataLoader (mask True = valid timestep)."""
    xs = [b["x"] for b in batch]
    ys = torch.stack([b["y"] for b in batch])
    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    bsz = len(xs)
    if bsz == 0:
        d = len(FEATURE_NAMES)
        return {
            "x": torch.zeros(0, 0, d),
            "y": ys,
            "lengths": lengths,
            "mask": torch.zeros(0, 0, dtype=torch.bool),
        }
    d = xs[0].shape[1]
    max_t = int(lengths.max())
    padded = torch.zeros(bsz, max_t, d)
    mask = torch.zeros(bsz, max_t, dtype=torch.bool)
    for i, x in enumerate(xs):
        t = x.shape[0]
        if t:
            padded[i, :t] = x
            mask[i, :t] = True
    return {"x": padded, "y": ys, "lengths": lengths, "mask": mask}
