"""Vector distance kernels and symmetric int8 scalar quantization (SQ8)."""

from __future__ import annotations

import numpy as np


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def cosine_distances_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Return cosine distance (1 - cosine_similarity) for unit-normalized or raw vectors."""
    if len(matrix) == 0:
        return np.empty(0, dtype=np.float32)
    q = normalize_rows(query)
    # matrix is assumed normalized when stored in index; dot product is fast
    sims = matrix @ q
    return (1.0 - sims).astype(np.float32)


def l2_squared_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if len(matrix) == 0:
        return np.empty(0, dtype=np.float32)
    diff = matrix - query
    return np.sum(diff * diff, axis=1, dtype=np.float32)


class SQ8Quantizer:
    """Symmetric per-dimension int8 scalar quantizer (4x memory compression vs float32)."""

    def __init__(self) -> None:
        self.scales: np.ndarray | None = None

    def fit(self, vectors: np.ndarray) -> "SQ8Quantizer":
        arr = np.asarray(vectors, dtype=np.float32)
        max_abs = np.max(np.abs(arr), axis=0)
        self.scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        return self

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        if self.scales is None:
            raise ValueError("SQ8Quantizer must be fitted before encoding.")
        arr = np.asarray(vectors, dtype=np.float32)
        q = np.rint(arr / self.scales)
        return np.clip(q, -127, 127).astype(np.int8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        if self.scales is None:
            raise ValueError("SQ8Quantizer must be fitted before decoding.")
        return codes.astype(np.float32) * self.scales

    def cosine_distances(self, query_fp32: np.ndarray, codes: np.ndarray) -> np.ndarray:
        if len(codes) == 0 or self.scales is None:
            return np.empty(0, dtype=np.float32)
        q = normalize_rows(query_fp32)
        # Reconstruct scaled dot product without materializing full float32 matrix
        weighted_q = q * self.scales
        approx_sims = codes.astype(np.float32) @ weighted_q
        return (1.0 - approx_sims).astype(np.float32)
