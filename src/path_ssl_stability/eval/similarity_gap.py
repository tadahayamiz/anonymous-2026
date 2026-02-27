from __future__ import annotations

"""Similarity-gap utilities.

The *similarity gap* at k is defined as:

  Δ_{q,k} = s_{q,(k)} - s_{q,(k+1)}

where s_{q,(i)} is the i-th highest cosine similarity for query q.
This is useful to assess whether kNN boundary effects could plausibly explain
top-k instability.
"""

from typing import Any, Dict

import numpy as np

from path_ssl_stability.eval.retrieval import topk_indices_and_sims_cosine


def gap_values_cosine(X: np.ndarray, *, k: int) -> np.ndarray:
    """Return per-query Δ_{q,k} values (cosine) as a 1D float32 array."""
    k = int(k)
    if k <= 0:
        raise ValueError(f"k must be >0, got {k}")
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape={X.shape}")
    if X.shape[0] <= k + 1:
        raise ValueError(f"Need N > k+1, got N={X.shape[0]} k={k}")
    _idx, sims = topk_indices_and_sims_cosine(X, k=k + 1)
    deltas = sims[:, k - 1] - sims[:, k]
    deltas = np.asarray(deltas, dtype=np.float32)
    return deltas[np.isfinite(deltas)]


def gap_summary_cosine(X: np.ndarray, *, k: int) -> Dict[str, Any]:
    """Compute summary statistics of similarity-gap Δ_{q,k} for cosine retrieval.

    Parameters
    ----------
    X:
        (N, D) embeddings
    k:
        gap boundary (needs k+1 neighbors available)

    Returns
    -------
    dict with keys: median, p10, p25, p75, p90, mean, n
    """
    k = int(k)
    if k <= 0:
        raise ValueError(f"k must be >0, got {k}")
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape={X.shape}")
    if X.shape[0] <= k + 1:
        raise ValueError(f"Need N > k+1, got N={X.shape[0]} k={k}")

    # We need top-(k+1) similarities to compute the boundary gap.
    deltas = gap_values_cosine(X, k=k)
    if deltas.size == 0:
        return {"median": float("nan"), "p10": float("nan"), "p25": float("nan"), "p75": float("nan"), "p90": float("nan"), "mean": float("nan"), "n": 0}

    q = np.quantile(deltas, [0.10, 0.25, 0.75, 0.90]).astype(np.float32)
    return {
        "median": float(np.median(deltas)),
        "p10": float(q[0]),
        "p25": float(q[1]),
        "p75": float(q[2]),
        "p90": float(q[3]),
        "mean": float(np.mean(deltas)),
        "n": int(deltas.size),
    }
