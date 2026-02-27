from __future__ import annotations

import numpy as np


def contingency_matrix(labels_a: np.ndarray, labels_b: np.ndarray, K: int) -> np.ndarray:
    """Contingency table counts for labels in [0, K)."""
    if labels_a.shape != labels_b.shape:
        raise ValueError(f"Shape mismatch: {labels_a.shape} vs {labels_b.shape}")
    out = np.zeros((int(K), int(K)), dtype=np.int64)
    aa = labels_a.astype(np.int64, copy=False)
    bb = labels_b.astype(np.int64, copy=False)
    for i in range(aa.shape[0]):
        out[int(aa[i]), int(bb[i])] += 1
    return out


def _comb2(n: np.ndarray) -> np.ndarray:
    n = n.astype(np.float64, copy=False)
    return n * (n - 1.0) / 2.0


def adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray, K: int) -> float:
    """Adjusted Rand Index (ARI) without external dependencies."""
    c = contingency_matrix(labels_a, labels_b, K=int(K)).astype(np.float64)
    n = float(c.sum())
    if n <= 1.0:
        return 1.0

    sum_comb_c = float(_comb2(c).sum())
    a = c.sum(axis=1)
    b = c.sum(axis=0)
    sum_comb_a = float(_comb2(a).sum())
    sum_comb_b = float(_comb2(b).sum())

    comb_n = n * (n - 1.0) / 2.0
    expected = (sum_comb_a * sum_comb_b) / comb_n if comb_n > 0 else 0.0
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if denom == 0:
        return 1.0
    return float((sum_comb_c - expected) / denom)
