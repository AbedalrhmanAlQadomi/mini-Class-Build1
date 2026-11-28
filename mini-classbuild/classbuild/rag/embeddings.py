"""Local text embedding service using sentence-transformers/all-MiniLM-L6-v2."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
DEVICE = "cpu"
BATCH_SIZE = 32


class EmbeddingError(Exception):
    """Base error for local embedding generation failures."""


class EmbeddingInputError(EmbeddingError):
    """Raised when texts or queries provided for embedding are invalid or empty."""


class EmbeddingModelUnavailableError(EmbeddingError):
    """Raised when the local embedding model cannot be imported or loaded."""


class EmbeddingResourceError(EmbeddingError):
    """Raised when embedding generation fails due to memory or runtime limits."""


class InvalidEmbeddingError(EmbeddingError):
    """Raised when the model returns malformed, non-finite, or zero vectors."""


@runtime_checkable
class TextEncoder(Protocol):
    """Minimal protocol satisfied by SentenceTransformer and offline test fakes."""

    def encode(self, texts: Sequence[str], **kwargs: Any) -> Any: ...


@lru_cache(maxsize=2)
def load_model(model_name: str = MODEL_NAME, device: str = DEVICE) -> TextEncoder:
    """Load the local SentenceTransformer model once per process and verify its dimension."""
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        raise EmbeddingModelUnavailableError(
            "The sentence-transformers package is not available. Run 'pip install -r requirements.txt'."
        ) from exc

    try:
        model = SentenceTransformer(model_name, device=device)
    except MemoryError as exc:
        raise EmbeddingResourceError(
            "Not enough memory to load the local embedding model."
        ) from exc
    except Exception as exc:
        raise EmbeddingModelUnavailableError(
            f"Could not load embedding model '{model_name}': {exc}"
        ) from exc

    get_dim = getattr(model, "get_sentence_embedding_dimension", None)
    if callable(get_dim):
        dim = get_dim()
        if dim is not None and dim != EMBEDDING_DIM:
            raise InvalidEmbeddingError(
                f"Expected embedding dimension {EMBEDDING_DIM}, got {dim}."
            )
    return model


def validate_embedding_matrix(
    matrix: Any,
    expected_rows: int | None = None,
    dimension: int = EMBEDDING_DIM,
) -> np.ndarray:
    """Validate shape, row count, finiteness, and non-zero norms; return float32 array."""
    try:
        arr = np.asarray(matrix, dtype=np.float32)
    except Exception as exc:
        raise InvalidEmbeddingError("Embedding output could not be converted to a numeric array.") from exc

    if arr.ndim != 2:
        raise InvalidEmbeddingError(
            f"Expected a 2D embedding matrix, got shape {arr.shape}."
        )
    if arr.shape[1] != dimension:
        raise InvalidEmbeddingError(
            f"Expected embedding dimension {dimension}, got {arr.shape[1]}."
        )
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise InvalidEmbeddingError(
            f"Expected {expected_rows} embedding vectors, got {arr.shape[0]}."
        )
    if arr.shape[0] == 0:
        raise InvalidEmbeddingError("Embedding matrix must contain at least one row.")
    if not np.all(np.isfinite(arr)):
        raise InvalidEmbeddingError("Embedding matrix contains NaN or infinite values.")

    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms == 0):
        raise InvalidEmbeddingError("Embedding matrix contains a zero-length vector.")

    return arr


class EmbeddingService:
    """Generates validated float32 embeddings for document chunks and user queries."""

    def __init__(
        self,
        model: TextEncoder | None = None,
        *,
        model_name: str = MODEL_NAME,
        device: str = DEVICE,
        batch_size: int = BATCH_SIZE,
        dimension: int = EMBEDDING_DIM,
    ) -> None:
        self._model = model
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.dimension = dimension

    def _get_model(self) -> TextEncoder:
        if self._model is None:
            self._model = load_model(self.model_name, device=self.device)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a non-empty sequence of non-empty texts in one batched call."""
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)) or len(texts) == 0:
            raise EmbeddingInputError("At least one text is required for embedding.")
        cleaned: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise EmbeddingInputError(f"Text at index {idx} must be a non-empty string.")
            cleaned.append(item.strip())

        model = self._get_model()
        try:
            raw = model.encode(
                cleaned,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=False,
                convert_to_numpy=True,
            )
        except EmbeddingError:
            raise
        except MemoryError as exc:
            raise EmbeddingResourceError(
                "Ran out of memory while generating embeddings."
            ) from exc
        except Exception as exc:
            raise EmbeddingModelUnavailableError(
                f"Embedding generation failed: {exc}"
            ) from exc

        return validate_embedding_matrix(
            raw, expected_rows=len(cleaned), dimension=self.dimension
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string and return a 1D float32 vector."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingInputError("Search query must be a non-empty string.")
        matrix = self.embed_texts([query.strip()])
        return matrix[0]
