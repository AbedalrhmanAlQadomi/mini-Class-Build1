"""Offline fake embedding encoders so tests never download Hugging Face models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from classbuild.rag.embeddings import EMBEDDING_DIM

_KEYWORDS = (
    "python",
    "variable",
    "dynamic",
    "typed",
    "type",
    "list",
    "lists",
    "mutable",
    "tuple",
    "tuples",
    "immutable",
    "function",
    "functions",
    "def",
    "loop",
    "loops",
    "dictionary",
    "string",
    "integer",
    "kubernetes",
    "pod",
    "docker",
    "container",
    "database",
    "sql",
    "recipe",
    "cooking",
    "pasta",
)


class FakeEncoder:
    """Deterministic 384-dim keyword-counting encoder recording every encode() call."""

    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def encode(self, texts: Sequence[str], **kwargs: Any) -> np.ndarray:
        batch = list(texts)
        self.calls.append(batch)
        rows = np.zeros((len(batch), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(batch):
            lower = text.lower()
            matched = False
            for kw_idx, kw in enumerate(_KEYWORDS):
                count = lower.count(kw)
                if count > 0 and kw_idx < self.dimension - 2:
                    rows[row_idx, kw_idx] = float(count)
                    matched = True
            if not matched:
                # Assign a deterministic orthogonal slot based on text hash so unrelated texts stay low similarity.
                slot = (len(_KEYWORDS) + (abs(hash(lower)) % (self.dimension - len(_KEYWORDS) - 1)))
                rows[row_idx, slot] = 1.0
        return rows


class BrokenEncoder:
    """Test double that returns chosen malformed output or raises a chosen error."""

    def __init__(self, *, output: Any = None, error: Exception | None = None) -> None:
        self.output = output
        self.error = error
        self.calls: list[list[str]] = []

    def encode(self, texts: Sequence[str], **kwargs: Any) -> Any:
        self.calls.append(list(texts))
        if self.error is not None:
            raise self.error
        return self.output
