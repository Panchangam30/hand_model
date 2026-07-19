"""Transformer training for handwritten stroke sequences."""

from .schema import FEATURE_NAMES, FORMAT_TAG
from .vocab import NUM_CLASSES, VOCAB_CHARS, char_to_id, id_to_char

__all__ = [
    "FEATURE_NAMES",
    "FORMAT_TAG",
    "NUM_CLASSES",
    "VOCAB_CHARS",
    "char_to_id",
    "id_to_char",
]
__version__ = "0.1.0"
