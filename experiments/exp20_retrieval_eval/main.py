# experiments/exp20_retrieval_eval/main.py
from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from path_ssl_stability.data import (
    DatasetSpec,
    build_probe_loaders_from_indices,
    make_or_load_split_indices,
)

from path_ssl_stability.splits import ensure_split_indices
from path_ssl_stability.features import (
    FeatureCache,
    resolve_ckpts,
    infer_step,
    ensure_features_cached,
    ArtifactFeatureStore,
    ensure_features_cached_artifact,
)
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.utils import set_seed
from path_ssl_stability.retrieval import (
    make_pairs,
    jaccard_topk,
    spearman_rank_topk,
)
from path_ssl_stability.index import ensure_knn_index, IndexStore
from path_ssl_stability.eval import ensure_eval
from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.ids import make_dataset_id, make_feat_id


def _resolve_pretrain_ckpt_dir(cfg: Dict[str, Any]) -> Tuple[str, Path, str]:
    """Resolve pretrain checkpoint directory (strict, no alias fallback).

    Policy:
      - pretrain.exp_name must be exactly "exp10_ssl_pretrain".
      - pretrain.run_name must be provided.
      - ckpt dir must be either <root>/exp10_ssl_pretrain/<run_name>/ckpts
        or .../checkpoints.
      - Optional pretrain.ckpt_dir is allowed only if it points under the
        expected run_dir and is within one of the allowed ckpt directories.

    Rationale: avoid mixing legacy/alias experiment names (e.g., exp12) and
    unintended results directories.
    """
    p = cfg["pretrain"]
    root = Path(str(p["root"]))

    exp_name = str(p.get("exp_name", "")).strip()
    if exp_name != "exp10_ssl_pretrain":
        raise ValueError(
            f"pretrain.exp_name must be 'exp10_ssl_pretrain' (got: {exp_name!r}). "
            "Re-run pretraining with exp10_ssl_pretrain and/or remove old exp12 results."
        )

    run_name = str(p.get("run_name", "")).strip()
    if not run_name:
        raise KeyError("pretrain.run_name must be specified (no auto inference).")

    run_dir = root / exp_name / run_name
    pretrain_id = f"{exp_name}/{run_name}"

    ckpt_dir_override = p.get("ckpt_dir", None)
    if ckpt_dir_override is not None:
        ckpt_dir = Path(str(ckpt_dir_override))
        try:
            rel = ckpt_dir.relative_to(run_dir)
        except Exception as e:
            raise ValueError(
                f"pretrain.ckpt_dir must be under {run_dir} (got: {ckpt_dir})."
            ) from e
        if not rel.parts or rel.parts[0] not in {"ckpts", "checkpoints"}:
            raise ValueError(
                f"pretrain.ckpt_dir must be within 'ckpts' or 'checkpoints' under {run_dir} (got: {ckpt_dir})."
            )
        return pretrain_id, ckpt_dir, run_name

    ckpt_dir = run_dir / "ckpts"
    if ckpt_dir.exists():
        return pretrain_id, ckpt_dir, run_name
    ckpt_dir2 = run_dir / "checkpoints"
    if ckpt_dir2.exists():
        return pretrain_id, ckpt_dir2, run_name

    raise FileNotFoundError(
        "pretrain ckpt_dir not found. Expected one of: "
        f"{ckpt_dir} or {ckpt_dir2}."
    )


def run(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    device = str(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    exp_name = str(cfg.get("exp_name", "exp20_retrieval_eval"))
    run_name = str(cfg.get("run_name", "run"))

    add_ts = bool(cfg.get("append_timestamp", False))
    rp = RunPaths.build(
        str(cfg.get("output_root", "results")),
        exp_name,
        run_name,
        add_timestamp=add_ts,
    )

    rp.run_dir().mkdir(parents=True, exist_ok=True)
    dump_yaml(rp.config_snapshot_path(), cfg)

    meta = {
        "device": device,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "seed": seed,
    }
    dump_json(rp.meta_path(), meta)

    # -------------------------
    # dataset + indices (artifact-backed, fixed by split_id)
    # -------------------------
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
        strict=bool(cfg.get("strict", False)),
    )
    img_size = int(ds_cfg.get("img_size", 96))

    # -------------------------
    # artifact store (recommended)
    # -------------------------
    store = maybe_store_from_cfg(cfg)

    dataset_id = str(ds_cfg.get("dataset_id") or "").strip() or make_dataset_id(ds_cfg)

    split_spec = dict(
        dataset_id=dataset_id,
        img_size=img_size,
        indices_seed=int(ds_cfg.get("indices_seed", seed)),
        n_samples=int(ds_cfg.get("n_samples", 1000)),
    )

    def _build_indices(split_id: str, split_dir: Path):
        raw_dir = split_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        indices, _ = make_or_load_split_indices(
            str(raw_dir),
            dataset_spec=dataset_spec,
            img_size=img_size,
            seed=split_spec["indices_seed"],      
            n_samples=split_spec["n_samples"],
        )
        return indices

    split_ref = ensure_split_indices(
        artifact_store=store,
        split_spec=split_spec,
        builder=_build_indices,
        cache_policy="use",
    )

    split_id = split_ref.split_id
    indices_hash = split_ref.indices_hash
    # NOTE: PyTorch 2.6+ defaults torch.load(weights_only=True), which can fail
    # for non-weight artifacts (e.g., numpy arrays saved via torch.save).
    # This file is produced by our pipeline (trusted), so explicitly disable
    # weights-only loading.
    indices = torch.load(str(split_ref.indices_path), map_location="cpu", weights_only=False)

    loaders = build_probe_loaders_from_indices(
        dataset_spec=dataset_spec,
        img_size=img_size,
        batch_size=int(ds_cfg.get("batch_size", 256)),
        num_workers=int(ds_cfg.get("num_workers", 2)),
        indices=indices,
    )

    # -------------------------
    # ckpts (from exp01)
    # -------------------------
    pretrain_id, ckpt_dir, pretrain_run_name = _resolve_pretrain_ckpt_dir(cfg)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"pretrain ckpt_dir not found: {ckpt_dir}")

    ckpt_policy = cfg.get("ckpt_policy", {}) or {}
    max_ckpts = int(ckpt_policy.get("max_ckpts", 30))
    start_from_step = ckpt_policy.get("start_from_step", None)
    start_from_step = int(start_from_step) if start_from_step is not None else None

    ckpts = resolve_ckpts(ckpt_dir, max_ckpts=max_ckpts, start_from_step=start_from_step)
    if not ckpts:
        raise RuntimeError(f"No ckpts selected from: {ckpt_dir}")

    ckpt_list = [{"name": p.name, "step": infer_step(p), "path": str(p)} for p in ckpts]
    dump_json(
        rp.run_dir() / "ckpt_list.json",
        {
            "pretrain_id": pretrain_id,
            "pretrain_run_name": pretrain_run_name,
            "ckpt_dir": str(ckpt_dir),
            "indices_hash": indices_hash,
            "selected": ckpt_list,
            "policy": {"max_ckpts": max_ckpts, "start_from_step": start_from_step},
        },
    )

    # -------------------------
    # feature cache (shared)
    # -------------------------
    # Feature cache (legacy) OR artifact-backed store (recommended)
    use_artifacts = bool(cfg.get("use_artifacts", True))
    default_cache_root = str(getattr(store, "root_dir", getattr(store, "root", "artifacts")))
    cache_root = str(cfg.get("cache_root", default_cache_root))
    cache = FeatureCache(cache_root)
    feat_store = ArtifactFeatureStore(store)

    emb_cfg = cfg.get("embedding", {}) or {}
    layer = str(emb_cfg.get("layer", "stage4"))
    dtype = str(emb_cfg.get("dtype", "fp16"))
    cache_policy = str(emb_cfg.get("cache_policy", "refresh"))  # re-dump -> refresh recommended

    for p in ckpts:
        if use_artifacts:
            feat_id = make_feat_id(
                dataset_id=dataset_id,
                split_id=split_id,
                pretrain_id=pretrain_id,
                ckpt_name=p.name,
                layer=layer,
                dtype=dtype,
            )
            ensure_features_cached_artifact(
                feat_store,
                feat_id=feat_id,
                ckpt_path=p,
                loaders=loaders,
                device=device,
                layer=layer,
                dtype=dtype,
                cache_policy=cache_policy,
                manifest={
                    "feat_id": feat_id,
                    "dataset_id": dataset_id,
                    "split_id": split_id,
                    "pretrain_id": pretrain_id,
                    "ckpt_name": p.name,
                    "ckpt_path": str(p),
                    "layer": layer,
                    "dtype": dtype,
                    "indices_hash": indices_hash,
                },
            )
        else:
            ensure_features_cached(
                cache=cache,
                pretrain_id=pretrain_run_name,
                ckpt_path=p,
                loaders=loaders,
                device=device,
                layers_to_cache=[layer],
                dtype=dtype,
                cache_policy=cache_policy,
            )

    if not use_artifacts:
        cache.write_manifest(
            pretrain_run_name,
            {
                "pretrain_id": pretrain_id,
                "cache_key": pretrain_run_name,
                "indices_hash": indices_hash,
                "dataset": ds_cfg,
                "layer": layer,
                "dtype": dtype,
                "cache_policy": cache_policy,
                "ckpts": [x["name"] for x in ckpt_list],
            },
        )

    # -------------------------
    # load embeddings and compute retrieval metrics
    # -------------------------
    retrieval_cfg = cfg.get("retrieval", {}) or {}
    split_for_retrieval = str(retrieval_cfg.get("split", "val"))
    ks = [int(k) for k in retrieval_cfg.get("k", [10, 20])]
    pair_mode = str(retrieval_cfg.get("pair_mode", "consecutive"))

    # --- index + metrics ---
    # We cache explicit top-k neighbor indices (kNN) under artifacts/index/{index_id}
    # to avoid O(N^2) recomputation across reruns.

    index_backend = str(retrieval_cfg.get("backend", "bruteforce"))
    index_metric = str(retrieval_cfg.get("metric", "cosine"))
    index_policy = str(retrieval_cfg.get("index_cache_policy", "use"))  # use | refresh

    index_store = IndexStore(store)
    knn_by_k: Dict[int, Dict[str, np.ndarray]] = {k: {} for k in ks}
    index_ids: Dict[str, Dict[int, str]] = {}  # ckpt -> k -> index_id

    for p in ckpts:
        ckpt_name = p.name
        if use_artifacts:
            feat_id = make_feat_id(
                dataset_id=dataset_id,
                split_id=split_id,
                pretrain_id=pretrain_id,
                ckpt_name=ckpt_name,
                layer=layer,
                dtype=dtype,
            )
            fb = feat_store.get(feat_id, split_for_retrieval)
            if fb is None:
                raise RuntimeError(f"Artifact feature miss: {feat_id}/{split_for_retrieval}")
        else:
            # legacy cache path
            fb = cache.get(pretrain_run_name, ckpt_name, layer, split_for_retrieval)
            if fb is None:
                raise RuntimeError(
                    f"Cache miss after ensure: {pretrain_id}/{ckpt_name}/{layer}/{split_for_retrieval}"
                )
            # When using legacy cache, we still need a deterministic parent ID for index.
            feat_id = make_feat_id(
                dataset_id=dataset_id,
                split_id=split_id,
                pretrain_id=pretrain_id,
                ckpt_name=ckpt_name,
                layer=layer,
                dtype=dtype,
            )

        X = fb.X.numpy().astype(np.float32)
        index_ids[ckpt_name] = {}

        for k in ks:
            ref = ensure_knn_index(
                artifact_store=store,
                feat_id=feat_id,
                X=X,
                k=k,
                metric=index_metric,
                backend=index_backend,
                cache_policy=index_policy,
                manifest={
                    "dataset_id": dataset_id,
                    "split_id": split_id,
                    "split": split_for_retrieval,
                    "indices_hash": indices_hash,
                    "pretrain_id": pretrain_id,
                    "ckpt_name": ckpt_name,
                    "layer": layer,
                    "dtype": dtype,
                },
            )
            index_ids[ckpt_name][k] = ref.index_id
            knn_by_k[k][ckpt_name] = index_store.load_knn(ref.index_id)

    # compute metrics from cached kNN
    names_sorted = sorted(list(index_ids.keys()))
    pairs = make_pairs(names_sorted, mode=pair_mode)
    results_list = []
    for a, b in pairs:
        by_k: Dict[int, Dict[str, float]] = {}
        for k in ks:
            by_k[k] = {
                "jaccard": jaccard_topk(knn_by_k[k][a], knn_by_k[k][b]),
                "spearman": spearman_rank_topk(knn_by_k[k][a], knn_by_k[k][b]),
            }
        from path_ssl_stability.retrieval import RetrievalResult

        results_list.append(RetrievalResult(a=a, b=b, by_k=by_k))

    # dump
    out = {
        "pretrain_id": pretrain_id,
        "indices_hash": indices_hash,
        "split": split_for_retrieval,
        "layer": layer,
        "pair_mode": pair_mode,
        "k": ks,
        "index": {
            "backend": index_backend,
            "metric": index_metric,
            "cache_policy": index_policy,
            "index_ids": {ck: {str(k): iid for k, iid in d.items()} for ck, d in index_ids.items()},
        },
        "pairs": [
            {
                "a": r.a,
                "b": r.b,
                "by_k": {str(k): r.by_k[k] for k in r.by_k.keys()},
            }
            for r in results_list
        ],
    }

    # -------------------------
    # eval artifact (recommended)
    # -------------------------
    # A single evaluation depends on many index_id values (ckpt x k), so we
    # bundle them into a deterministic parent ID and store metrics under
    # artifacts/eval/{eval_id}/.
    query_set_id = f"{dataset_id}:{split_id}:{split_for_retrieval}"
    eval_cfg = {
        "split": split_for_retrieval,
        "layer": layer,
        "dtype": dtype,
        "pair_mode": pair_mode,
        "ks": ks,
        "index_backend": index_backend,
        "index_metric": index_metric,
        "index_cache_policy": index_policy,
    }

    eval_ref = ensure_eval(
        artifact_store=store,
        index_ids=out["index"]["index_ids"],
        query_set_id=query_set_id,
        eval_cfg=eval_cfg,
        metrics=out,
        cache_policy=str(retrieval_cfg.get("eval_cache_policy", "refresh")),
        manifest_extra={
            "dataset_id": dataset_id,
            "split_id": split_id,
            "indices_hash": indices_hash,
            "pretrain_id": pretrain_id,
        },
    )

    # Keep the legacy output in the run directory for convenience, but include
    # a pointer to the canonical eval artifact.
    dump_json(
        rp.run_dir() / "retrieval_metrics.json",
        {"eval_id": eval_ref.eval_id, "eval_dir": str(eval_ref.eval_dir), "payload": out},
    )

    dump_json(
        rp.summary_path(),
        {
            "n_ckpts": len(ckpts),
            "n_samples": int(ds_cfg.get("n_samples", 1000)),
            "split": split_for_retrieval,
            "layer": layer,
            "ks": ks,
            "pair_mode": pair_mode,
            "indices_hash": indices_hash,
            "pretrain_id": pretrain_id,
            "cache_root": cache_root,
            "eval_id": eval_ref.eval_id,
            "eval_dir": str(eval_ref.eval_dir),
        },
    )

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()}")
