# src/path_ssl_stability/retrieval.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


def l2norm(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalize."""
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (nrm + eps)


def topk_indices_cosine(X: np.ndarray, k: int) -> np.ndarray:
    """
    X: (N, D)
    Return: (N, k) neighbor indices for each row by cosine similarity, excluding self.

    Notes:
      - O(N^2) time/memory (sim matrix). Keep N modest (e.g., 1k~5k).
      - Uses argpartition then sort within top-k.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape={X.shape}")
    if k <= 0:
        raise ValueError(f"k must be >0, got {k}")

    Xn = l2norm(X.astype(np.float32))
    sim = Xn @ Xn.T  # (N, N)
    np.fill_diagonal(sim, -np.inf)

    k_eff = min(k, sim.shape[1] - 1)
    idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]

    row = np.arange(sim.shape[0])[:, None]
    svals = sim[row, idx]
    order = np.argsort(-svals, axis=1)
    return idx[row, order].astype(np.int64)


def topk_indices_and_sims_cosine(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k neighbor indices AND similarities by cosine similarity.

    Parameters
    ----------
    X:
        (N, D)
    k:
        number of neighbors to return (excluding self)

    Returns
    -------
    idx:
        (N, k) neighbor indices
    sims:
        (N, k) cosine similarities aligned with idx

    Notes
    -----
    This shares the same computation path as :func:`topk_indices_cosine` and is
    intended for diagnostics such as similarity-gap (s_k - s_{k+1}).
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape={X.shape}")
    if k <= 0:
        raise ValueError(f"k must be >0, got {k}")

    Xn = l2norm(X.astype(np.float32))
    sim = Xn @ Xn.T  # (N, N)
    np.fill_diagonal(sim, -np.inf)

    k_eff = min(k, sim.shape[1] - 1)
    idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]

    row = np.arange(sim.shape[0])[:, None]
    svals = sim[row, idx]
    order = np.argsort(-svals, axis=1)
    idx_sorted = idx[row, order].astype(np.int64)
    sims_sorted = svals[row, order].astype(np.float32)
    return idx_sorted, sims_sorted


def jaccard_topk(knn_a: np.ndarray, knn_b: np.ndarray) -> float:
    """
    Mean Jaccard of neighbor SETS across queries.
    knn_*: (N, k) int
    """
    if knn_a.shape != knn_b.shape:
        raise ValueError(f"Shape mismatch: {knn_a.shape} vs {knn_b.shape}")
    N, _k = knn_a.shape
    s = 0.0
    for i in range(N):
        a = set(knn_a[i].tolist())
        b = set(knn_b[i].tolist())
        s += len(a & b) / len(a | b)
    return float(s / N)


def spearman_rank_topk(knn_a: np.ndarray, knn_b: np.ndarray) -> float:
    """
    Mean Spearman rank correlation on the intersection of top-k IDs.

    For each query:
      - take intersection IDs (ordered by knn_a ranks)
      - correlate their ranks between A and B (ranks already)
    Skip queries with <2 intersected neighbors.
    """
    from math import isnan

    if knn_a.shape != knn_b.shape:
        raise ValueError(f"Shape mismatch: {knn_a.shape} vs {knn_b.shape}")

    N, k = knn_a.shape
    vals: List[float] = []

    for i in range(N):
        a = knn_a[i].tolist()
        b = knn_b[i].tolist()
        pos_a = {nid: r for r, nid in enumerate(a)}
        pos_b = {nid: r for r, nid in enumerate(b)}

        inter = [nid for nid in a if nid in pos_b]
        if len(inter) < 2:
            continue

        ra = np.array([pos_a[nid] for nid in inter], dtype=np.float32)
        rb = np.array([pos_b[nid] for nid in inter], dtype=np.float32)

        # Pearson on ranks (Spearman)
        ra = ra - ra.mean()
        rb = rb - rb.mean()
        denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
        if denom <= 0:
            continue
        corr = float((ra @ rb) / denom)
        if not isnan(corr):
            vals.append(corr)

    return float(np.mean(vals)) if vals else float("nan")


def make_pairs(names: List[str], mode: str = "consecutive") -> List[Tuple[str, str]]:
    """
    mode:
      - consecutive: (0,1), (1,2), ...
      - allpairs: all i<j
    """
    if mode == "allpairs":
        out: List[Tuple[str, str]] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                out.append((names[i], names[j]))
        return out

    # default consecutive
    return [(names[i], names[i + 1]) for i in range(len(names) - 1)]


@dataclass(frozen=True)
class RetrievalResult:
    a: str
    b: str
    by_k: Dict[int, Dict[str, float]]  # e.g. {10: {"jaccard":..., "spearman":...}}


def compute_retrieval_metrics_from_embeddings(
    X_by_name: Dict[str, np.ndarray],
    ks: Iterable[int] = (10, 20),
    pair_mode: str = "consecutive",
) -> List[RetrievalResult]:
    """
    Compute retrieval stability metrics among multiple checkpoints.

    X_by_name: {ckpt_name: (N,D) embedding}
    ks: list of k for top-k neighbors
    pair_mode: "consecutive" or "allpairs"
    """
    names = list(X_by_name.keys())
    # Keep deterministic order: assume caller passes sorted; if not, sort
    names = sorted(names)

    ks = [int(k) for k in ks]
    knn: Dict[int, Dict[str, np.ndarray]] = {k: {} for k in ks}

    for name in names:
        X = X_by_name[name]
        for k in ks:
            knn[k][name] = topk_indices_cosine(X, k=k)

    pairs = make_pairs(names, mode=pair_mode)
    out: List[RetrievalResult] = []
    for a, b in pairs:
        by_k: Dict[int, Dict[str, float]] = {}
        for k in ks:
            by_k[k] = {
                "jaccard": jaccard_topk(knn[k][a], knn[k][b]),
                "spearman": spearman_rank_topk(knn[k][a], knn[k][b]),
            }
        out.append(RetrievalResult(a=a, b=b, by_k=by_k))
    return out


def compute_retrieval_metrics_from_knn(
    knn_by_name: Dict[str, np.ndarray],
    *,
    pair_mode: str = "consecutive",
) -> List[RetrievalResult]:
    """Compute retrieval stability metrics given precomputed top-k neighbors.

    Parameters
    ----------
    knn_by_name:
        {ckpt_name: (N,k) neighbor indices}
    pair_mode:
        "consecutive" or "allpairs"
    """
    names = sorted(list(knn_by_name.keys()))
    pairs = make_pairs(names, mode=pair_mode)
    out: List[RetrievalResult] = []
    for a, b in pairs:
        knn_a = knn_by_name[a]
        knn_b = knn_by_name[b]
        by_k: Dict[int, Dict[str, float]] = {
            int(knn_a.shape[1]): {
                "jaccard": jaccard_topk(knn_a, knn_b),
                "spearman": spearman_rank_topk(knn_a, knn_b),
            }
        }
        out.append(RetrievalResult(a=a, b=b, by_k=by_k))
    return out
