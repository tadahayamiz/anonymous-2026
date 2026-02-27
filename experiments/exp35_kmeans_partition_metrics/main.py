# experiments/exp35_kmeans_partition_metrics/main.py
from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple

import re

import numpy as np
import torch

from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.artifacts.ids import stable_hash_id
from path_ssl_stability.cluster.kmeans import kmeans_fit_predict
from path_ssl_stability.eval.features import ArtifactFeatureStore
from path_ssl_stability.index import IndexStore
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.metrics.partition import adjusted_rand_index, contingency_matrix
from path_ssl_stability.utils import set_seed
from path_ssl_stability.viz.reorder import hungarian_reorder_max_diag


_STEP_RE = re.compile(r"step_(\d+)")


def _ckpt_step_int(ckpt_name: str) -> int:
    """Extract integer step from ckpt filename like 'step_000512.pt'."""
    m = _STEP_RE.search(ckpt_name)
    if not m:
        return 0
    try:
        return int(m.group(1))
    except Exception:
        return 0


def _pair_seed(base: int, ckpt_a: str, ckpt_b: str, K: int) -> int:
    """Deterministic per-pair seed (avoid Python's randomized hash)."""
    sa = _ckpt_step_int(ckpt_a)
    sb = _ckpt_step_int(ckpt_b)
    s = (int(base) + 1000003 * sa + 1009 * sb + 37 * int(K)) & 0xFFFFFFFF
    return int(s)


def _same_index_init_indices(*, n: int, K: int, seed: int) -> np.ndarray:
    """Same-init via same *sample indices* used as initial centers.

    Choose K distinct sample indices once (deterministically) and use X[idxs]
    as initial centers for each checkpoint's k-means.
    """
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    if K > n:
        raise ValueError(f"K={K} exceeds n={n}")
    rng = np.random.default_rng(int(seed))
    idxs = rng.choice(int(n), size=int(K), replace=False)
    return np.asarray(idxs, dtype=np.int64)


def _load_json(path: Path) -> Dict[str, Any]:
    import json

    return json.loads(path.read_text())


def run(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    exp_name = str(cfg.get("exp_name", "exp35_kmeans_partition_metrics"))
    run_name = str(cfg.get("run_name", "run"))
    add_ts = bool(cfg.get("append_timestamp", True))

    rp = RunPaths.build(
        str(cfg.get("output_root", "results")),
        exp_name,
        run_name,
        add_timestamp=add_ts,
    )
    rp.run_dir().mkdir(parents=True, exist_ok=True)
    dump_yaml(rp.config_snapshot_path(), cfg)
    dump_json(
        rp.meta_path(),
        {"seed": seed, "torch_version": torch.__version__, "platform": platform.platform()},
    )

    store = maybe_store_from_cfg(cfg)
    index_store = IndexStore(store)
    feat_store = ArtifactFeatureStore(store)

    eval_id = str(cfg.get("eval_id", "")).strip()
    if not eval_id:
        raise KeyError("cfg.eval_id is required (from exp20 eval artifact)")

    eval_dir = store.eval_dir(eval_id)
    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"eval metrics not found: {metrics_path}")
    metrics = _load_json(metrics_path)

    index_ids = metrics["index"]["index_ids"]
    split = str(cfg.get("split") or (metrics.get("eval_cfg") or {}).get("split") or "val")

    ckpt_names = sorted(list(index_ids.keys()))
    W = int(cfg.get("late_phase_window", 50))
    if W > 0 and len(ckpt_names) > W + 1:
        ckpt_names = ckpt_names[-(W + 1) :]

    pairs: List[Tuple[str, str]] = [(ckpt_names[i], ckpt_names[i + 1]) for i in range(len(ckpt_names) - 1)]

    km_cfg = cfg.get("kmeans", {}) or {}
    Ks = [int(x) for x in list(km_cfg.get("Ks", [10, 20, 50, 100]))]
    floor_restarts = int(km_cfg.get("floor_restarts", 10))
    max_iter = int(km_cfg.get("max_iter", 300))
    tol = float(km_cfg.get("tol", 1e-4))
    base_rs = int(km_cfg.get("random_state", 0))

    hm_cfg = cfg.get("heatmap", {}) or {}
    repK = int(hm_cfg.get("representative_K", 20))
    if repK not in Ks:
        # Allow representative_K outside Ks but keep behavior explicit.
        Ks_sorted = sorted(set(Ks + [repK]))
        Ks = Ks_sorted

    # Cache: index_id -> X
    _X_cache: Dict[str, np.ndarray] = {}

    def _load_X_for_ckpt(ckpt_name: str) -> np.ndarray:
        # Pick any available k in the eval index_ids mapping to resolve feat_id.
        kid_map = index_ids[ckpt_name]
        if not isinstance(kid_map, dict) or not kid_map:
            raise KeyError(f"eval metrics index_ids[{ckpt_name}] is empty")
        # Prefer k=20 if present (common default)
        k_keys = sorted([str(k) for k in kid_map.keys()])
        pick = None
        for kk in k_keys:
            if str(kk) == "20":
                pick = kk
                break
        if pick is None:
            pick = k_keys[0]
        index_id = str(kid_map[pick])
        if index_id in _X_cache:
            return _X_cache[index_id]
        man = index_store.load_manifest(index_id)
        feat_id = str(man.get("feat_id", "")).strip()
        if not feat_id:
            raise KeyError(f"index manifest missing feat_id: {index_store.manifest_path(index_id)}")
        batch = feat_store.get(feat_id, split=split)
        if batch is None:
            raise FileNotFoundError(f"features not found: feat_id={feat_id} split={split}")
        X = batch.X.detach().cpu().numpy().astype(np.float32, copy=False)
        _X_cache[index_id] = X
        return X

    # ----- compute -----
    floor_ari: Dict[int, List[float]] = {K: [] for K in Ks}
    consec_ari: Dict[int, List[float]] = {K: [] for K in Ks}

    # Phase 1 (paper figures): choose "median" exemplars for heatmaps at repK.
    # Track per-ckpt floor ARI distribution (init0 vs init_r) and per-pair consecutive ARI at repK.
    floor_rep_ari_by_ckpt: Dict[str, List[float]] = {str(c): [] for c in ckpt_names}
    consec_rep_ari_by_pair: Dict[Tuple[str, str], float] = {}

    # Floor: for each ckpt, compute ARI(init0, init_r) for r=1..R-1.
    for ckpt in ckpt_names:
        X = _load_X_for_ckpt(ckpt)
        for K in Ks:
            y0, c0 = kmeans_fit_predict(
                X,
                K=K,
                init="k-means++",
                random_state=base_rs,
                max_iter=max_iter,
                tol=tol,
            )
            for r in range(1, max(2, floor_restarts)):
                yr, _cr = kmeans_fit_predict(
                    X,
                    K=K,
                    init="k-means++",
                    random_state=base_rs + r,
                    max_iter=max_iter,
                    tol=tol,
                )
                v = adjusted_rand_index(y0, yr, K=K)
                floor_ari[K].append(v)
                if int(K) == int(repK):
                    floor_rep_ari_by_ckpt[str(ckpt)].append(float(v))

            # Keep one set of init0 centers for optional heatmap floor example.
            # (We will recompute deterministically later for the selected ckpt/K.)
            _ = c0

    # Consecutive: SAME-INIT comparison (no warm-start).
    #
    # We intentionally do NOT initialize ckpt_{t+1} from the optimized centroids at ckpt_t.
    # Instead, both ckpt_t and ckpt_{t+1} are optimized starting from the same initialization
    # rule ("same index init"). This isolates representation changes from k-means path
    # continuity.
    for a, b in pairs:
        Xa = _load_X_for_ckpt(a)
        Xb = _load_X_for_ckpt(b)
        for K in Ks:
            init_idxs = _same_index_init_indices(
                n=Xa.shape[0],
                K=K,
                seed=_pair_seed(base_rs, a, b, K),
            )
            ya, _ca = kmeans_fit_predict(
                Xa,
                K=K,
                init=Xa[init_idxs],
                random_state=base_rs,
                max_iter=max_iter,
                tol=tol,
            )
            yb, _cb = kmeans_fit_predict(
                Xb,
                K=K,
                init=Xb[init_idxs],
                random_state=base_rs,
                max_iter=max_iter,
                tol=tol,
            )
            v = adjusted_rand_index(ya, yb, K=K)
            consec_ari[K].append(v)
            if int(K) == int(repK):
                consec_rep_ari_by_pair[(str(a), str(b))] = float(v)

    # Representative examples for heatmap (visual aid only).
    # Phase 1: pick "median" exemplars at repK to avoid cherry-picking.
    # - Floor: choose the ckpt whose median(init0 vs init_r ARI) is closest to the global median.
    # - Consecutive: choose the pair whose ARI is closest to the global median.
    floor_ckpt = ckpt_names[-1]
    try:
        per_ckpt_med = {
            c: (float(np.median(vs)) if len(vs) else float("nan")) for c, vs in floor_rep_ari_by_ckpt.items()
        }
        valid_vals = [v for v in per_ckpt_med.values() if np.isfinite(v)]
        if valid_vals:
            global_med = float(np.median(valid_vals))
            floor_ckpt = min(
                (c for c, v in per_ckpt_med.items() if np.isfinite(v)),
                key=lambda c: abs(per_ckpt_med[c] - global_med),
            )
    except Exception:
        pass

    consec_pair = pairs[-1] if pairs else (ckpt_names[-1], ckpt_names[-1])
    try:
        valid_pairs = [(p, v) for p, v in consec_rep_ari_by_pair.items() if np.isfinite(v)]
        if valid_pairs:
            global_med = float(np.median([v for _p, v in valid_pairs]))
            consec_pair = min(valid_pairs, key=lambda pv: abs(pv[1] - global_med))[0]
    except Exception:
        pass

    # Floor heatmap: same ckpt, init0 vs init1
    Xf = _load_X_for_ckpt(floor_ckpt)
    y0, _c0 = kmeans_fit_predict(
        Xf,
        K=repK,
        init="k-means++",
        random_state=base_rs,
        max_iter=max_iter,
        tol=tol,
    )
    y1, _c1 = kmeans_fit_predict(
        Xf,
        K=repK,
        init="k-means++",
        random_state=base_rs + 1,
        max_iter=max_iter,
        tol=tol,
    )
    floor_counts = contingency_matrix(y0, y1, K=repK)
    fr, fc = hungarian_reorder_max_diag(floor_counts)

    # Consecutive heatmap: SAME-INIT (same index init)
    a, b = consec_pair
    Xa = _load_X_for_ckpt(a)
    Xb = _load_X_for_ckpt(b)
    init_idxs = _same_index_init_indices(
        n=Xa.shape[0],
        K=repK,
        seed=_pair_seed(base_rs, a, b, repK),
    )
    ya, _ca = kmeans_fit_predict(
        Xa,
        K=repK,
        init=Xa[init_idxs],
        random_state=base_rs,
        max_iter=max_iter,
        tol=tol,
    )
    yb, _cb = kmeans_fit_predict(
        Xb,
        K=repK,
        init=Xb[init_idxs],
        random_state=base_rs,
        max_iter=max_iter,
        tol=tol,
    )
    consec_counts = contingency_matrix(ya, yb, K=repK)
    cr, cc = hungarian_reorder_max_diag(consec_counts)

    # ----- write outputs -----
    analysis_id = stable_hash_id(
        {
            "kind": "kmeans_partition_metrics",
            "eval_id": eval_id,
            "split": split,
            "ckpts": ckpt_names,
            "pairs": pairs,
            "Ks": Ks,
            "floor_restarts": floor_restarts,
            "consecutive_init": "same_index_init",
            "kmeans": {"max_iter": max_iter, "tol": tol, "random_state": base_rs},
            "repK": repK,
        },
        prefix="analysis",
    )
    out_dir = store.analysis_dir(analysis_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save manifest and metrics
    dump_json(
        out_dir / "manifest.json",
        {
            "analysis_id": analysis_id,
            "kind": "kmeans_partition_metrics",
            "eval_id": eval_id,
            "split": split,
            "ckpt_names": ckpt_names,
            "pairs": pairs,
            "Ks": Ks,
            "floor_restarts": floor_restarts,
            "consecutive_init": "same_index_init",
            "kmeans": {"max_iter": max_iter, "tol": tol, "random_state": base_rs},
            "heatmap": {"representative_K": repK, "floor_ckpt": floor_ckpt, "consecutive_pair": list(consec_pair)},
        },
    )

    dump_json(
        out_dir / "kmeans_partition.json",
        {
            "Ks": Ks,
            "floor_ari": {str(K): floor_ari[K] for K in Ks},
            "consecutive_ari": {str(K): consec_ari[K] for K in Ks},
        },
    )

    dump_json(
        out_dir / f"heatmap_floor_K{repK}.json",
        {"K": repK, "counts": floor_counts.tolist(), "row_order": fr, "col_order": fc},
    )
    dump_json(
        out_dir / f"heatmap_consecutive_K{repK}.json",
        {"K": repK, "counts": consec_counts.tolist(), "row_order": cr, "col_order": cc},
    )

    # Write a run-local pointer for convenience
    dump_json(rp.run_dir() / "analysis_pointer.json", {"analysis_id": analysis_id, "analysis_dir": str(out_dir)})

    print(f"[OK] analysis_id={analysis_id} -> {out_dir}")
