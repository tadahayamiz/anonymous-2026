# experiments/exp33_graph_metrics/main.py
from __future__ import annotations

import platform
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.artifacts.ids import stable_hash_id
from path_ssl_stability.eval.graph_metrics import (
    edge_overlap_ratio,
    cluster_top_m_by_intra_degree,
    cluster_top_m_by_centroid,
    cluster_medoid_approx,
    gallery_set_from_prototypes,
    jaccard_index,
    knn_edges,
    node_jaccard_topk,
    normalized_mutual_information,
    partition_flip_rate,
    try_leiden_partition,
)
from path_ssl_stability.index import IndexStore
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.utils import set_seed
from path_ssl_stability.eval.features import ArtifactFeatureStore


def _load_json(path: Path) -> Dict[str, Any]:
    import json

    return json.loads(path.read_text())


def run(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    exp_name = str(cfg.get("exp_name", "exp33_graph_metrics"))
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

    eval_id = str(cfg.get("eval_id", "")).strip()
    if not eval_id:
        eval_id = str(os.getenv("EVAL_ID", "")).strip()
    if not eval_id:
        raise KeyError(
            "cfg.eval_id is required (from exp20 retrieval_metrics.json). "
            "Set it in config.yaml or provide env var EVAL_ID."
        )

    eval_dir = store.eval_dir(eval_id)
    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"eval metrics not found: {metrics_path}")

    metrics = _load_json(metrics_path)
    index_ids = metrics["index"]["index_ids"]
    split = str((metrics.get("eval_cfg") or {}).get("split") or "val")

    graph_cfg = cfg.get("graph", {}) or {}
    k = int(graph_cfg.get("k", 20))
    mode = str(graph_cfg.get("mode", "mutual"))
    use_leiden = bool(graph_cfg.get("leiden", False))
    resolution = float(graph_cfg.get("resolution", 1.0))
    top_m = int(graph_cfg.get("top_m", 3))
    proto_mode = str(graph_cfg.get("proto_mode", "intra_degree")).lower().strip()
    proto_modes = graph_cfg.get("proto_modes")
    if proto_modes is None:
        proto_modes = [proto_mode]
    proto_modes = [str(m).lower().strip() for m in list(proto_modes)]
    medoid_candidates_L = int(graph_cfg.get("medoid_candidates_L", 50))
    baseline_seed_a = int(graph_cfg.get("baseline_seed_a", 0))
    baseline_seed_b = int(graph_cfg.get("baseline_seed_b", 1))
    compute_seed_noise = bool(graph_cfg.get("compute_seed_noise", True))
    late_phase_window = int(graph_cfg.get("late_phase_window", 50))
    pair_mode = str(graph_cfg.get("pair_mode", "consecutive")).lower().strip()

    # Run mode gate: in smoke mode, Leiden is typically disabled.
    # In real runs, Leiden is required (and missing deps should raise).
    run_mode = str(cfg.get("run_mode") or os.environ.get("RUN_MODE") or "smoke").lower().strip()
    if run_mode not in {"smoke", "real"}:
        raise ValueError(f"Unknown run_mode: {run_mode} (expected 'smoke' or 'real')")
    if run_mode == "real":
        # Force-enable Leiden in real runs to match the paper protocol.
        use_leiden = True
        from path_ssl_stability.eval.graph_metrics import assert_leiden_available

        assert_leiden_available()

    ckpt_names = sorted(list(index_ids.keys()))

    if pair_mode != "consecutive":
        raise ValueError(f"Unsupported pair_mode: {pair_mode} (expected 'consecutive')")

    # Late-phase window: take the last (W+1) checkpoints to form W consecutive pairs.
    if late_phase_window > 0 and len(ckpt_names) > late_phase_window + 1:
        ckpt_names = ckpt_names[-(late_phase_window + 1) :]

    pairs: List[Tuple[str, str]] = []
    pairs = [(ckpt_names[i], ckpt_names[i + 1]) for i in range(len(ckpt_names) - 1)]

    rows: List[Dict[str, Any]] = []

    feat_store = ArtifactFeatureStore(store)
    _feat_cache: Dict[str, np.ndarray] = {}

    def _load_X_for_index(index_id: str) -> np.ndarray:
        """Load embeddings aligned to the index order via the index manifest."""
        if index_id in _feat_cache:
            return _feat_cache[index_id]
        man = index_store.load_manifest(index_id)
        feat_id = str(man.get("feat_id", "")).strip()
        if not feat_id:
            raise KeyError(f"index manifest missing feat_id: {index_store.manifest_path(index_id)}")
        batch = feat_store.get(feat_id, split=split)
        if batch is None:
            raise FileNotFoundError(f"features not found: feat_id={feat_id} split={split}")
        X = batch.X.detach().cpu().numpy().astype(np.float32, copy=False)
        _feat_cache[index_id] = X
        return X

    def _proto_gallery_for_mode(*, mode_name: str, X: np.ndarray, edges_und: np.ndarray, labels: np.ndarray) -> Tuple[set[int], Dict[str, Any]]:
        """Build prototype gallery set for a given selection mode."""
        mode_name = str(mode_name).lower().strip()
        if mode_name == "intra_degree":
            protos = cluster_top_m_by_intra_degree(edges_undirected=edges_und, labels=labels, top_m=top_m)
            gal = gallery_set_from_prototypes(protos)
            meta = {"proto_mode": mode_name, "proto_top_m": int(top_m), "proto_gallery_size": int(len(gal))}
            return gal, meta
        if mode_name == "centroid_topm":
            protos = cluster_top_m_by_centroid(X=X, labels=labels, top_m=top_m)
            gal = gallery_set_from_prototypes(protos)
            meta = {"proto_mode": mode_name, "proto_top_m": int(top_m), "proto_gallery_size": int(len(gal))}
            return gal, meta
        if mode_name == "medoid_approx":
            med = cluster_medoid_approx(X=X, labels=labels, candidates_L=medoid_candidates_L)
            protos = {int(c): [int(i)] for c, i in med.items()}
            gal = gallery_set_from_prototypes(protos)
            meta = {
                "proto_mode": mode_name,
                "proto_top_m": 1,
                "proto_gallery_size": int(len(gal)),
                "medoid_candidates_L": int(medoid_candidates_L),
            }
            return gal, meta
        raise ValueError(f"Unknown proto_mode: {mode_name} (expected intra_degree|centroid_topm|medoid_approx)")

    def _proto_metrics_all_modes(*, X_a: np.ndarray, X_b: np.ndarray, edges_a: np.ndarray, edges_b: np.ndarray, labels_a: np.ndarray, labels_b: np.ndarray) -> Dict[str, Any]:
        """Compute prototype turnover for all requested modes.

        Returns a dict with:
          - proto_mode: primary mode (first in proto_modes)
          - proto_by_mode: {mode: {proto_turnover, proto_gallery_jaccard, ...}}
        """
        by_mode: Dict[str, Any] = {}
        for m in proto_modes:
            gal_a, meta_a = _proto_gallery_for_mode(mode_name=m, X=X_a, edges_und=edges_a, labels=labels_a)
            gal_b, meta_b = _proto_gallery_for_mode(mode_name=m, X=X_b, edges_und=edges_b, labels=labels_b)
            j = jaccard_index(gal_a, gal_b)
            by_mode[m] = {
                "proto_gallery_jaccard": float(j),
                "proto_turnover": float(1.0 - j),
                "proto_gallery_size_a": int(meta_a.get("proto_gallery_size", len(gal_a))),
                "proto_gallery_size_b": int(meta_b.get("proto_gallery_size", len(gal_b))),
                "proto_top_m": int(meta_a.get("proto_top_m", top_m)),
            }
            if "medoid_candidates_L" in meta_a:
                by_mode[m]["medoid_candidates_L"] = int(meta_a["medoid_candidates_L"])

        primary = proto_modes[0] if proto_modes else proto_mode
        if primary in by_mode:
            by_mode[primary]["is_primary"] = True
        return {"proto_mode": primary, "proto_by_mode": by_mode}

    for a, b in pairs:
        iid_a = index_ids[a][str(k)]
        iid_b = index_ids[b][str(k)]

        knn_a = index_store.load_knn(iid_a)
        knn_b = index_store.load_knn(iid_b)

        if knn_a.shape != knn_b.shape:
            raise ValueError(f"kNN shape mismatch: {knn_a.shape} vs {knn_b.shape} ({a} vs {b})")

        # Node-wise neighbor overlap
        node_j = node_jaccard_topk(knn_a, knn_b)

        # Graph edges and overlap
        edges_a = knn_edges(knn_a, mode=mode)
        edges_b = knn_edges(knn_b, mode=mode)
        eover = edge_overlap_ratio(edges_a, edges_b)

        out: Dict[str, Any] = {
            "pair_kind": "consecutive",
            "a": a,
            "b": b,
            "k": int(k),
            "mode": mode,
            "node_jaccard_mean": float(np.mean(node_j)),
            "node_jaccard_median": float(np.median(node_j)),
            "node_jaccard_q25": float(np.quantile(node_j, 0.25)),
            "node_jaccard_q75": float(np.quantile(node_j, 0.75)),
            "edge_overlap": float(eover),
            "n_nodes": int(knn_a.shape[0]),
            "n_edges_a": int(edges_a.shape[0]),
            "n_edges_b": int(edges_b.shape[0]),
        }

        # Optional Leiden NMI
        if use_leiden:
            # Leiden expects undirected edges
            und_a = knn_edges(knn_a, mode="undirected") if mode == "directed" else knn_edges(knn_a, mode="undirected")
            und_b = knn_edges(knn_b, mode="undirected") if mode == "directed" else knn_edges(knn_b, mode="undirected")

            la = try_leiden_partition(edges_undirected=und_a, n_nodes=int(knn_a.shape[0]), seed=seed, resolution=resolution)
            lb = try_leiden_partition(edges_undirected=und_b, n_nodes=int(knn_b.shape[0]), seed=seed, resolution=resolution)
            if (la is not None) and (lb is not None):
                out["leiden_nmi"] = normalized_mutual_information(la.labels, lb.labels)
                out["leiden_flip_rate"] = partition_flip_rate(la.labels, lb.labels)
                out["leiden_n_comms_a"] = int(la.n_communities)
                out["leiden_n_comms_b"] = int(lb.n_communities)

                # Prototype gallery turnover (cluster-free), with selectable prototype definition.
                X_a = _load_X_for_index(iid_a)
                X_b = _load_X_for_index(iid_b)
                proto = _proto_metrics_all_modes(
                    X_a=X_a,
                    X_b=X_b,
                    edges_a=und_a,
                    edges_b=und_b,
                    labels_a=np.asarray(la.labels, dtype=np.int64),
                    labels_b=np.asarray(lb.labels, dtype=np.int64),
                )
                out.update({"proto_mode": proto["proto_mode"], "proto_by_mode": proto["proto_by_mode"]})
                pm = proto["proto_mode"]
                if pm in proto["proto_by_mode"]:
                    pv = proto["proto_by_mode"][pm]
                    out["proto_gallery_jaccard"] = float(pv["proto_gallery_jaccard"])
                    out["proto_turnover"] = float(pv["proto_turnover"])
                    out["proto_top_m"] = int(pv["proto_top_m"])
                    out["proto_gallery_size_a"] = int(pv["proto_gallery_size_a"])
                    out["proto_gallery_size_b"] = int(pv["proto_gallery_size_b"])
            else:
                out["leiden_nmi"] = None
                out["leiden_flip_rate"] = None
                out["leiden_n_comms_a"] = None
                out["leiden_n_comms_b"] = None
                out["proto_gallery_jaccard"] = None
                out["proto_turnover"] = None
                out["proto_mode"] = proto_modes[0] if proto_modes else proto_mode
                out["proto_by_mode"] = None
                out["proto_top_m"] = int(top_m)
                out["proto_gallery_size_a"] = None
                out["proto_gallery_size_b"] = None

        rows.append(out)

    # -------------------------
    # Seed-noise baseline: same checkpoint, different Leiden seeds
    # -------------------------
    if use_leiden and compute_seed_noise:
        for t in ckpt_names:
            iid_t = index_ids[t][str(k)]
            knn_t = index_store.load_knn(iid_t)
            und_t = knn_edges(knn_t, mode="undirected")

            la0 = try_leiden_partition(edges_undirected=und_t, n_nodes=int(knn_t.shape[0]), seed=baseline_seed_a, resolution=resolution)
            la1 = try_leiden_partition(edges_undirected=und_t, n_nodes=int(knn_t.shape[0]), seed=baseline_seed_b, resolution=resolution)

            outb: Dict[str, Any] = {
                "pair_kind": "seed_noise",
                "a": t,
                "b": t,
                "k": int(k),
                "mode": mode,
                "n_nodes": int(knn_t.shape[0]),
                "baseline_seed_a": int(baseline_seed_a),
                "baseline_seed_b": int(baseline_seed_b),
            }

            if (la0 is not None) and (la1 is not None):
                outb["leiden_nmi"] = normalized_mutual_information(la0.labels, la1.labels)
                outb["leiden_flip_rate"] = partition_flip_rate(la0.labels, la1.labels)
                outb["leiden_n_comms_a"] = int(la0.n_communities)
                outb["leiden_n_comms_b"] = int(la1.n_communities)

                X_t = _load_X_for_index(iid_t)
                proto = _proto_metrics_all_modes(
                    X_a=X_t,
                    X_b=X_t,
                    edges_a=und_t,
                    edges_b=und_t,
                    labels_a=np.asarray(la0.labels, dtype=np.int64),
                    labels_b=np.asarray(la1.labels, dtype=np.int64),
                )
                outb.update({"proto_mode": proto["proto_mode"], "proto_by_mode": proto["proto_by_mode"]})
                pm = proto["proto_mode"]
                if pm in proto["proto_by_mode"]:
                    pv = proto["proto_by_mode"][pm]
                    outb["proto_gallery_jaccard"] = float(pv["proto_gallery_jaccard"])
                    outb["proto_turnover"] = float(pv["proto_turnover"])
                    outb["proto_top_m"] = int(pv["proto_top_m"])
                    outb["proto_gallery_size_a"] = int(pv["proto_gallery_size_a"])
                    outb["proto_gallery_size_b"] = int(pv["proto_gallery_size_b"])
            else:
                outb["leiden_nmi"] = None
                outb["leiden_flip_rate"] = None
                outb["leiden_n_comms_a"] = None
                outb["leiden_n_comms_b"] = None
                outb["proto_gallery_jaccard"] = None
                outb["proto_turnover"] = None
                outb["proto_mode"] = proto_modes[0] if proto_modes else proto_mode
                outb["proto_by_mode"] = None
                outb["proto_top_m"] = int(top_m)
                outb["proto_gallery_size_a"] = None
                outb["proto_gallery_size_b"] = None

            rows.append(outb)

    summary: Dict[str, Any] = {
        "n_pairs": len(rows),
        "n_ckpts": len(ckpt_names),
    }
    if use_leiden:
        nmi_vals = [r.get("leiden_nmi") for r in rows if r.get("leiden_nmi") is not None]
        flip_vals = [r.get("leiden_flip_rate") for r in rows if r.get("leiden_flip_rate") is not None]
        proto_vals = [r.get("proto_turnover") for r in rows if r.get("proto_turnover") is not None]
        if len(nmi_vals) > 0:
            summary["leiden_nmi"] = {
                "mean": float(np.mean(nmi_vals)),
                "median": float(np.median(nmi_vals)),
                "q25": float(np.quantile(nmi_vals, 0.25)),
                "q75": float(np.quantile(nmi_vals, 0.75)),
            }
        if len(flip_vals) > 0:
            summary["leiden_flip_rate"] = {
                "mean": float(np.mean(flip_vals)),
                "median": float(np.median(flip_vals)),
                "q25": float(np.quantile(flip_vals, 0.25)),
                "q75": float(np.quantile(flip_vals, 0.75)),
            }
        if len(proto_vals) > 0:
            summary["proto_turnover"] = {
                "mean": float(np.mean(proto_vals)),
                "median": float(np.median(proto_vals)),
                "q25": float(np.quantile(proto_vals, 0.25)),
                "q75": float(np.quantile(proto_vals, 0.75)),
            }

    # -------------------------
    # Write analysis artifact (canonical)
    # -------------------------
    analysis_spec = {
        "kind": "fig3b_graph_metrics",
        "eval_id": eval_id,
        "run_mode": run_mode,
        "graph": {
            "k": k,
            "mode": mode,
            "leiden": use_leiden,
            "resolution": resolution,
            "pair_mode": pair_mode,
            "late_phase_window": late_phase_window,
            "top_m": top_m,
            "compute_seed_noise": compute_seed_noise,
            "baseline_seed_a": baseline_seed_a,
            "baseline_seed_b": baseline_seed_b,
        },
        "n_pairs": len(rows),
        "n_ckpts": len(ckpt_names),
    }
    analysis_id = stable_hash_id(analysis_spec, prefix="ana")
    ana_dir = store.analysis_dir(analysis_id)
    ana_dir.mkdir(parents=True, exist_ok=True)
    out_path = ana_dir / "graph_metrics.json"
    dump_json(out_path, {"analysis_id": analysis_id, "analysis_spec": analysis_spec, "summary": summary, "rows": rows})
    store.write_manifest(ana_dir / "manifest.json", {"analysis_id": analysis_id, "analysis_spec": analysis_spec})

    # Keep a lightweight pointer + convenience copy in the run directory.
    dump_json(
        rp.run_dir() / "analysis_pointer.json",
        {"analysis_id": analysis_id, "analysis_dir": str(ana_dir), "graph_metrics": str(out_path)},
    )
    dump_json(
        rp.run_dir() / "graph_metrics.json",
        {"analysis_id": analysis_id, "analysis_dir": str(ana_dir), "summary": summary, "rows": rows},
    )
    dump_json(rp.summary_path(), {"analysis_id": analysis_id, "analysis_dir": str(ana_dir), "n_pairs": len(rows)})

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()} | analysis_id={analysis_id}")
