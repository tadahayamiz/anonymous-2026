from __future__ import annotations

"""Calibration utilities (reusable across experiments).

Keep this module lightweight and reusable. Experiment-specific orchestration
(I/O, run_dir layout, logging) should live under `experiments/`.
"""

from typing import Any, Dict, List

import numpy as np

from path_ssl_stability.retrieval import jaccard_topk, spearman_rank_topk, topk_indices_cosine
from path_ssl_stability.eval.similarity_gap import gap_values_cosine


def toy_calib_fp16_fp32_metrics(
    *,
    seed: int,
    n_ckpts: int,
    n: int,
    d: int,
    ks: List[int],
) -> Dict[str, Any]:
    """Create toy fp16 vs fp32 calibration metrics.

    This produces an object compatible with the retrieval_metrics schema used by
    plotting code (e.g., exp90).
    """

    rng = np.random.default_rng(int(seed))
    pairs = []
    selected = []
    gap_pool: Dict[int, List[float]] = {int(k): [] for k in ks}

    for i in range(int(n_ckpts)):
        step = int(i * 100)
        name32 = f"toy_ckpt_{i:03d}::fp32"
        name16 = f"toy_ckpt_{i:03d}::fp16"

        X32 = rng.normal(size=(int(n), int(d))).astype(np.float32)
        # emulate fp16 pathway: cast to fp16 then back to fp32 for cosine computation
        X16 = X32.astype(np.float16).astype(np.float32)

        # Similarity-gap is a property of the retrieval boundary on a *single* embedding set.
        # For calibration, we summarize gaps on the fp32 side (baseline).
        for k in ks:
            try:
                gap_pool[int(k)].extend(gap_values_cosine(X32, k=int(k)).tolist())
            except Exception:
                # If k is too large for this toy setting, skip.
                pass

        by_k: Dict[str, Dict[str, float]] = {}
        for k in ks:
            kk = str(int(k))
            knn32 = topk_indices_cosine(X32, k=int(k))
            knn16 = topk_indices_cosine(X16, k=int(k))
            by_k[kk] = {
                "jaccard": float(jaccard_topk(knn16, knn32)),
                "spearman": float(spearman_rank_topk(knn16, knn32)),
            }

        pairs.append({"a": name16, "b": name32, "by_k": by_k})
        selected.append({"name": name32, "step": step})

    return {
        "layer": "stage4",
        "split": "toy",
        "pair_mode": "calib_fp16_fp32",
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
