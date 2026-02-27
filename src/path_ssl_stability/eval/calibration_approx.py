from __future__ import annotations

"""Approximate-search calibration utilities (reusable across experiments).

This module provides:

* A toy generator used in CI/smoke tests (no external deps).
* Optional FAISS-based approximate kNN for real runs.

Experiment orchestration (I/O, run_dir layout) must live under `experiments/`.
"""

from typing import Any, Dict, List, Tuple

import numpy as np

from path_ssl_stability.retrieval import jaccard_topk, spearman_rank_topk, topk_indices_cosine
from path_ssl_stability.eval.similarity_gap import gap_values_cosine


def toy_calib_approx_metrics(
    *,
    seed: int,
    n_ckpts: int,
    n: int,
    d: int,
    ks: List[int],
    noise_std: float = 0.03,
) -> Dict[str, Any]:
    """Create toy calibration metrics for "approximate search".

    We emulate approximate retrieval by perturbing embeddings with small noise,
    which can swap near-boundary neighbors while keeping the overall structure.

    The output schema matches `retrieval_metrics.json` consumed by plotting code.
    """

    rng = np.random.default_rng(int(seed))
    pairs = []
    selected = []
    gap_pool: Dict[int, List[float]] = {int(k): [] for k in ks}

    for i in range(int(n_ckpts)):
        step = int(i * 100)
        name_exact = f"toy_ckpt_{i:03d}::exact"
        name_approx = f"toy_ckpt_{i:03d}::approx"

        X = rng.normal(size=(int(n), int(d))).astype(np.float32)

        # Similarity-gap is summarized on the baseline (exact) side.
        for k in ks:
            try:
                gap_pool[int(k)].extend(gap_values_cosine(X, k=int(k)).tolist())
            except Exception:
                pass

        # emulate an approximate index/search by a small perturbation
        X_approx = (X + rng.normal(scale=float(noise_std), size=X.shape)).astype(np.float32)

        by_k: Dict[str, Dict[str, float]] = {}
        for k in ks:
            kk = str(int(k))
            knn_exact = topk_indices_cosine(X, k=int(k))
            knn_approx = topk_indices_cosine(X_approx, k=int(k))
            by_k[kk] = {
                "jaccard": float(jaccard_topk(knn_approx, knn_exact)),
                "spearman": float(spearman_rank_topk(knn_approx, knn_exact)),
            }

        pairs.append({"a": name_approx, "b": name_exact, "by_k": by_k})
        selected.append({"name": name_exact, "step": step})

    return {
        "layer": "stage4",
        "split": "toy",
        "pair_mode": "calib_approx",
        "pairs": pairs,
        "gap_by_k": {
            str(int(k)): {
                "median": float(np.median(np.asarray(vals, dtype=np.float32))) if len(vals) else float("nan"),
                "p10": float(np.quantile(np.asarray(vals, dtype=np.float32), 0.10)) if len(vals) else float("nan"),
                "p25": float(np.quantile(np.asarray(vals, dtype=np.float32), 0.25)) if len(vals) else float("nan"),
                "p75": float(np.quantile(np.asarray(vals, dtype=np.float32), 0.75)) if len(vals) else float("nan"),
                "p90": float(np.quantile(np.asarray(vals, dtype=np.float32), 0.90)) if len(vals) else float("nan"),
                "mean": float(np.mean(np.asarray(vals, dtype=np.float32))) if len(vals) else float("nan"),
                "n": int(len(vals)),
            }
            for k, vals in gap_pool.items()
        },
        "ckpt_list": {"selected": selected},
    }


def _normalize_rows_l2(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    denom = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return (X / denom).astype(np.float32)


def faiss_ivf_knn(
    *,
    X: np.ndarray,
    k: int,
    nlist: int,
    nprobe: int,
    metric: str = "cosine",
    train_samples: int | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute kNN using FAISS IVF (optional dependency).

    Returns (indices, meta). This is intended for real runs (not CI).
    """

    try:
        import faiss  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "FAISS is required for IVF approximate calibration. "
            "Install faiss-cpu or faiss-gpu, or run in toy-mode."
        ) from e

    if metric not in {"cosine", "ip", "l2"}:
        raise ValueError(f"Unsupported metric: {metric}")

    Xf = np.asarray(X, dtype=np.float32)
    if metric in {"cosine", "ip"}:
        Xf = _normalize_rows_l2(Xf)
        faiss_metric = faiss.METRIC_INNER_PRODUCT
    else:
        faiss_metric = faiss.METRIC_L2

    d = int(Xf.shape[1])
    quantizer = faiss.IndexFlat(d, faiss_metric)
    index = faiss.IndexIVFFlat(quantizer, d, int(nlist), faiss_metric)

    # Train IVF on a subset to avoid huge cost for large N (caller can control)
    if train_samples is None:
        train_samples = min(int(Xf.shape[0]), max(256, int(nlist) * 40))
    train_samples = int(train_samples)
    if train_samples < int(nlist):
        train_samples = int(nlist)
    train_samples = min(train_samples, int(Xf.shape[0]))
    xt = Xf[:train_samples]

    index.train(xt)
    index.add(Xf)
    index.nprobe = int(nprobe)

    distances, indices = index.search(Xf, int(k))
    meta = {
        "backend": "faiss_ivf",
        "metric": metric,
        "nlist": int(nlist),
        "nprobe": int(nprobe),
        "train_samples": int(train_samples),
        "distances_dtype": str(distances.dtype),
    }
    return indices.astype(np.int64), meta
