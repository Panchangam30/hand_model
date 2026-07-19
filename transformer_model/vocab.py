"""Vocabulary for single-character stroke classification (A–Z, a–z, then 0–9)."""

from __future__ import annotations

# Keep in sync with data/capture guided order and index.html VOCAB_CHARS.
VOCAB_CHARS: tuple[str, ...] = (
    *map(chr, range(ord("A"), ord("Z") + 1)),
    *map(chr, range(ord("a"), ord("z") + 1)),
    *map(str, range(10)),
)
NUM_CLASSES: int = len(VOCAB_CHARS)


def char_to_id(ch: str) -> int | None:
    if len(ch) != 1:
        return None
    try:
        return VOCAB_CHARS.index(ch)
    except ValueError:
        return None


def id_to_char(i: int) -> str:
    return VOCAB_CHARS[i]
