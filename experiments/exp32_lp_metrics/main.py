# experiments/exp32_lp_metrics/main.py
from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.data import DatasetSpec, build_probe_loaders_from_indices
from path_ssl_stability.eval.features import ensure_features_cached_artifact, ArtifactFeatureStore
from path_ssl_stability.index import IndexStore
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.utils import set_seed
from path_ssl_stability.ids import stable_hash_id, make_feat_id, make_dataset_id


def _to_np(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    else:
        x = np.asarray(x)
    if x.dtype == np.float16:
        x = x.astype(np.float32, copy=False)
    return x


def _ridge_closed_form(X: np.ndarray, y_pm1: np.ndarray, lam: float) -> np.ndarray:
    # Use float64 for stability
    X64 = X.astype(np.float64, copy=False)
    y64 = y_pm1.astype(np.float64, copy=False)
    d = X64.shape[1]
    A = X64.T @ X64 + lam * np.eye(d, dtype=np.float64)
    b = X64.T @ y64
    w = np.linalg.solve(A, b)
    return w.astype(np.float32)


def _zscore_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    return mu, sd


def _zscore_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def _acc_binary(scores: np.ndarray, y_true01: np.ndarray) -> float:
    pred = (scores > 0).astype(np.int64)
    return float((pred == y_true01.astype(np.int64)).mean())


def _jaccard_per_query(knn_a: np.ndarray, knn_b: np.ndarray) -> np.ndarray:
    # knn: (N, k)
    if knn_a.shape != knn_b.shape:
        raise ValueError(f"Shape mismatch: {knn_a.shape} vs {knn_b.shape}")
    N, _k = knn_a.shape
    out = np.zeros((N,), dtype=np.float32)
    for i in range(N):
        a = set(knn_a[i].tolist())
        b = set(knn_b[i].tolist())
        out[i] = float(len(a & b)) / float(len(a | b))
    return out


def _resolve_pretrain_ckpt_dir(cfg: Dict[str, Any]) -> Tuple[str, Path, str]:
    p = cfg["pretrain"]
    exp_name = str(p.get("exp_name", "exp10_center_pretrain"))
    root = Path(str(p["root"]))
    run_name = str(p.get("run_name", "")).strip()
    if not run_name:
        raise KeyError("pretrain.run_name must be specified")

    ckpt_subdir = str(p.get("ckpt_subdir", "ckpts"))
    ckpt_dir = root / exp_name / run_name / ckpt_subdir
    pretrain_id = f"{exp_name}/{run_name}"
    return pretrain_id, ckpt_dir, run_name


def run(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    exp_name = str(cfg.get("exp_name", "exp32_lp_metrics"))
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
    feat_store = ArtifactFeatureStore(store)

    eval_id = str(cfg.get("eval_id", "")).strip()
    if not eval_id:
        raise KeyError("cfg.eval_id is required (from exp20 retrieval_metrics.json)")

    eval_dir = store.eval_dir(eval_id)
    metrics_path = eval_dir / "metrics.json"
    manifest_path = eval_dir / "manifest.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"eval metrics not found: {metrics_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"eval manifest not found: {manifest_path}")

    metrics = __import__("json").loads(metrics_path.read_text())
    manifest = __import__("json").loads(manifest_path.read_text())

    # Dataset spec (needed only if we must extract missing features)
    ds_cfg = cfg["dataset"]
    dataset_spec = DatasetSpec(
        kind=str(ds_cfg["kind"]),
        data_root=str(ds_cfg["data_root"]),
        h5_path_template=ds_cfg.get("h5_path_template", None),
        images_key=str(ds_cfg.get("images_key", "images")),
        labels_key=str(ds_cfg.get("labels_key", "labels")),
        x_path_template=ds_cfg.get("x_path_template", None),
        y_path_template=ds_cfg.get("y_path_template", None),
        split_name_map=ds_cfg.get("split_name_map", None),
        x_key=ds_cfg.get("x_key", None),
        y_key=ds_cfg.get("y_key", None),
        strict=bool(ds_cfg.get("strict", False)),
    )
    img_size = int(ds_cfg.get("img_size", 96))

    split_id = str(manifest.get("split_id", "")).strip()
    if not split_id:
        raise KeyError("eval manifest missing split_id")

    # Resolve split indices path (prefer artifact store layout)
    dataset_id_guess = str(manifest.get("dataset_id", "")).strip() or make_dataset_id(ds_cfg)
    split_indices_path = store.indices_dir(dataset_id_guess, split_id) / "indices.pt"
    if not split_indices_path.exists():
        # legacy fallback (older layout)
        legacy = Path(str(cfg.get("artifacts_root", cfg.get("cache_root", "artifacts")))) / "splits" / split_id / "indices.pt"
        if legacy.exists():
            split_indices_path = legacy
        else:
            raise FileNotFoundError(f"split indices not found: {split_indices_path} (and legacy {legacy})")

    indices = torch.load(str(split_indices_path), map_location="cpu", weights_only=False)

    loaders = build_probe_loaders_from_indices(
        dataset_spec=dataset_spec,
        img_size=img_size,
        batch_size=int(ds_cfg.get("batch_size", 256)),
        num_workers=int(ds_cfg.get("num_workers", 2)),
        indices=indices,
    )

    emb_cfg = cfg.get("embedding", {}) or {}
    layer = str(emb_cfg.get("layer", "stage4"))
    dtype = str(emb_cfg.get("dtype", "fp16"))

    probe_cfg = cfg.get("probe", {}) or {}
    lam = float(probe_cfg.get("lambda", 1.0))
    split_train = str(probe_cfg.get("split_train", "train"))
    split_eval = str(probe_cfg.get("split_eval", "val"))

    # ckpt list from eval metrics
    index_ids = metrics["index"]["index_ids"]
    ckpt_names = sorted(list(index_ids.keys()))

    pretrain_id, ckpt_dir, _ = _resolve_pretrain_ckpt_dir(cfg)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"pretrain ckpt_dir not found: {ckpt_dir}")

    ckpt_paths = {n: ckpt_dir / n for n in ckpt_names}
    for n, p in ckpt_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"ckpt missing: {p} (name={n})")

    dataset_id = str(ds_cfg.get("dataset_id") or "").strip() or make_dataset_id(ds_cfg)

    # 1) Ridge probe per ckpt
    acc_by_ckpt: Dict[str, float] = {}
    for ckpt_name in ckpt_names:
        ckpt_path = ckpt_paths[ckpt_name]
        feat_id = make_feat_id(
            dataset_id=dataset_id,
            split_id=split_id,
            pretrain_id=pretrain_id,
            ckpt_name=ckpt_name,
            layer=layer,
            dtype=dtype,
        )

        for sp in [split_train, split_eval]:
            ensure_features_cached_artifact(
                feat_store,
                feat_id=feat_id,
                ckpt_path=ckpt_path,
	                # ensure only the requested split is cached (Artifact API does not accept `splits=`)
	                loaders={sp: loaders[sp]},
                device=str(cfg.get("device", "cpu")),
                layer=layer,
                dtype=dtype,
                cache_policy=str(emb_cfg.get("cache_policy", "use")),
                manifest={
                    "dataset_id": dataset_id,
                    "split_id": split_id,
                    "pretrain_id": pretrain_id,
                    "ckpt_name": ckpt_name,
                    "layer": layer,
                    "dtype": dtype,
                    "split": sp,
                },
            )

        p_tr = store.feat_path(feat_id, split_train)
        p_va = store.feat_path(feat_id, split_eval)
        d_tr = torch.load(str(p_tr), map_location="cpu", weights_only=False)
        d_va = torch.load(str(p_va), map_location="cpu", weights_only=False)
        Xtr = _to_np(d_tr["X"])
        ytr = _to_np(d_tr["y"]).reshape(-1)
        Xva = _to_np(d_va["X"])
        yva = _to_np(d_va["y"]).reshape(-1)

        if ytr.ndim != 1:
            raise ValueError(f"probe expects 1D labels; got {ytr.shape} (ckpt={ckpt_name})")

        mu, sd = _zscore_fit(Xtr)
        Xtrz = _zscore_apply(Xtr, mu, sd)
        Xvaz = _zscore_apply(Xva, mu, sd)

        y_pm1 = (ytr.astype(np.int64) * 2 - 1).astype(np.int64)
        w = _ridge_closed_form(Xtrz, y_pm1, lam=lam)
        scores = Xvaz @ w
        acc_by_ckpt[ckpt_name] = _acc_binary(scores, y_true01=yva.astype(np.int64))

    # 2) Instability probability per pair from cached kNN indices
    inst_cfg = cfg.get("instability", {}) or {}
    k = int(inst_cfg.get("k", 10))
    tau = float(inst_cfg.get("tau", 0.30))

    index_store = IndexStore(store)

    pairs: List[Tuple[str, str]] = []
    if "pairs" in metrics:
        pairs = [(p["a"], p["b"]) for p in metrics["pairs"]]
    else:
        for i in range(len(ckpt_names) - 1):
            pairs.append((ckpt_names[i], ckpt_names[i + 1]))

    rows: List[Dict[str, Any]] = []
    for a, b in pairs:
        iid_a = index_ids[a][str(k)]
        iid_b = index_ids[b][str(k)]
        knn_a = index_store.load_knn(iid_a)
        knn_b = index_store.load_knn(iid_b)
        j = _jaccard_per_query(knn_a, knn_b)
        p_le = float(np.mean((j <= tau).astype(np.float32)))

        acc_a = float(acc_by_ckpt[a])
        acc_b = float(acc_by_ckpt[b])
        rows.append(
            {
                "a": a,
                "b": b,
                "delta_ridge_acc": acc_b - acc_a,
                "ridge_acc_a": acc_a,
                "ridge_acc_b": acc_b,
                "instab_p_jaccard_le_tau": p_le,
                "tau": tau,
                "k": k,
                "layer": layer,
            }
        )

    # 3) Write analysis artifact (tables only)
    analysis_spec = {
        "kind": "fig3a_metrics",
        "eval_id": eval_id,
        "dataset_id": dataset_id,
        "split_id": split_id,
        "pretrain_id": pretrain_id,
        "layer": layer,
        "dtype": dtype,
        "probe": {"lambda": lam, "split_train": split_train, "split_eval": split_eval},
        "instability": {"k": k, "tau": tau},
        "n_pairs": len(rows),
        "n_ckpts": len(ckpt_names),
    }
    analysis_id = stable_hash_id(analysis_spec, prefix="ana")
    ana_dir = store.analysis_dir(analysis_id)
    (ana_dir / "tables").mkdir(parents=True, exist_ok=True)

    import csv

    table_path = ana_dir / "tables" / "fig3a_metrics.csv"
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    store.write_manifest(ana_dir / "manifest.json", {"analysis_id": analysis_id, "analysis_spec": analysis_spec})

    dump_json(
        rp.run_dir() / "analysis_pointer.json",
        {"analysis_id": analysis_id, "analysis_dir": str(ana_dir), "table": str(table_path)},
    )
    dump_json(rp.summary_path(), {"analysis_id": analysis_id, "n_pairs": len(rows), "table": str(table_path)})

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()} | analysis_id={analysis_id}")
