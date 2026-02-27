# experiments/exp22_calib_approx/main.py
from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

import numpy as np

from path_ssl_stability.data import (
    DatasetSpec,
    build_probe_loaders_from_indices,
    make_or_load_split_indices,
)
from path_ssl_stability.splits import ensure_split_indices
from path_ssl_stability.features import (
    ArtifactFeatureStore,
    resolve_ckpts,
    infer_step,
    ensure_features_cached_artifact,
)
from path_ssl_stability.eval.calibration_approx import (
    toy_calib_approx_metrics,
    faiss_ivf_knn,
)
from path_ssl_stability.eval.similarity_gap import gap_values_cosine
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.utils import set_seed
from path_ssl_stability.retrieval import (
    jaccard_topk,
    spearman_rank_topk,
    topk_indices_cosine,
)
from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.ids import make_dataset_id, make_feat_id


def _resolve_pretrain_ckpt_dir(cfg: Dict[str, Any]) -> Tuple[str, Path, str]:
    """Resolve pretrain checkpoint directory (strict, no alias fallback).

    Keep this identical to exp20/exp21 to avoid accidental mixing of legacy
    experiments/results.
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

    exp_name = str(cfg.get("exp_name", "exp22_calib_approx"))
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

    # NOTE: Phase-3 focuses on toy-mode for CI. Real-mode (FAISS IVF/HNSW)
    # will be wired in a later phase with optional dependencies.
    if bool(cfg.get("toy", True)):
        toy = cfg.get("toy_cfg", {}) or {}
        n_ckpts = int(toy.get("n_ckpts", 8))
        n = int(toy.get("n", 64))
        d = int(toy.get("d", 16))
        noise_std = float(toy.get("noise_std", 0.03))
        ks = list(cfg.get("ks", [20]))

        out = toy_calib_approx_metrics(seed=seed, n_ckpts=n_ckpts, n=n, d=d, ks=ks, noise_std=noise_std)

        dump_json(rp.run_dir() / "ckpt_list.json", out["ckpt_list"])
        dump_json(rp.run_dir() / "retrieval_metrics.json", {k: v for k, v in out.items() if k != "ckpt_list"})

        if bool(cfg.get("write_done_file", True)):
            (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

        print(f"[DONE] {rp.run_dir()}")
        return

    # -------------------------
    # real-mode: exact vs approximate search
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
    indices = torch.load(str(split_ref.indices_path), map_location="cpu", weights_only=False)

    loaders = build_probe_loaders_from_indices(
        dataset_spec=dataset_spec,
        img_size=img_size,
        batch_size=int(ds_cfg.get("batch_size", 256)),
        num_workers=int(ds_cfg.get("num_workers", 2)),
        indices=indices,
    )

    # ckpts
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

    # eval config
    eval_cfg = cfg.get("eval_cfg", {}) or {}
    split = str(eval_cfg.get("split", "val"))
    layer = str(eval_cfg.get("layer", "stage4"))
    dtype = str(eval_cfg.get("dtype", "fp32"))
    metric = str(eval_cfg.get("metric", "cosine"))
    if metric != "cosine":
        raise ValueError(f"Only cosine is supported for exp22 calibration (got metric={metric!r}).")

    # approx config (FAISS IVF)
    approx_cfg = cfg.get("approx_cfg", {}) or {}
    nlist = int(approx_cfg.get("nlist", 256))
    nprobe = int(approx_cfg.get("nprobe", 16))
    train_samples = approx_cfg.get("train_samples", None)
    train_samples = int(train_samples) if train_samples is not None else None

    ks = [int(k) for k in (cfg.get("ks", [20]) or [20])]

    # feature store
    feat_store = ArtifactFeatureStore(store)

    pairs: List[Dict[str, Any]] = []
    gap_pool: Dict[int, List[float]] = {int(k): [] for k in ks}

    for ckpt_path in ckpts:
        ckpt_name = ckpt_path.name

        feat_id = make_feat_id(
            dataset_id=dataset_id,
            pretrain_id=pretrain_id,
            ckpt_name=ckpt_name,
            layer=layer,
            dtype=dtype,
            split_id=split_id,
        )

        feat_manifest = {
            "kind": "features",
            "dataset_id": dataset_id,
            "pretrain_id": pretrain_id,
            "ckpt": ckpt_name,
            "layer": layer,
            "dtype": dtype,
            "split_id": split_id,
            "indices_hash": indices_hash,
        }

        ensure_features_cached_artifact(
            feat_store,
            feat_id=feat_id,
            ckpt_path=ckpt_path,
            loaders={split: loaders[split]},
            device=device,
            layer=layer,
            dtype=dtype,
            cache_policy=str(cfg.get("cache_policy", "use")),
            manifest=feat_manifest,
        )

        batch = feat_store.get(feat_id, split)
        if batch is None:
            raise RuntimeError(f"Feature cache miss after ensure: feat_id={feat_id} split={split}")
        X = batch.X.detach().cpu().float().numpy().astype(np.float32, copy=False)

        by_k: Dict[str, Dict[str, float]] = {}
        for k in ks:
            # baseline gap is computed on exact side
            try:
                gap_pool[int(k)].extend(gap_values_cosine(X, k=int(k)).tolist())
            except Exception:
                pass

            knn_exact = topk_indices_cosine(X, k=int(k))
            knn_approx, approx_meta = faiss_ivf_knn(
                X=X,
                k=int(k),
                nlist=nlist,
                nprobe=nprobe,
                metric=metric,
                train_samples=train_samples,
            )

            kk = str(int(k))
            by_k[kk] = {
                "jaccard": float(jaccard_topk(knn_approx, knn_exact)),
                "spearman": float(spearman_rank_topk(knn_approx, knn_exact)),
            }
            # store per-k approx meta (small) for debugging/repro
            by_k[kk]["approx_nlist"] = int(approx_meta.get("nlist", nlist))
            by_k[kk]["approx_nprobe"] = int(approx_meta.get("nprobe", nprobe))

        pairs.append(
            {
                "a": f"{ckpt_name}::approx_ivf",
                "b": f"{ckpt_name}::exact",
                "by_k": by_k,
            }
        )

    # write outputs
    dump_json(
        rp.run_dir() / "ckpt_list.json",
        {
            "pretrain_id": pretrain_id,
            "pretrain_run_name": pretrain_run_name,
            "ckpt_dir": str(ckpt_dir),
            "indices_hash": indices_hash,
            "selected": ckpt_list,
            "policy": {"max_ckpts": max_ckpts, "start_from_step": start_from_step},
            "approx_cfg": {"backend": "faiss_ivf", "nlist": nlist, "nprobe": nprobe, "train_samples": train_samples},
            "eval_cfg": {"split": split, "layer": layer, "dtype": dtype, "metric": metric},
        },
    )

    def _summ(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"median": float("nan"), "p10": float("nan"), "p25": float("nan"), "p75": float("nan"), "p90": float("nan"), "mean": float("nan"), "n": 0}
        a = np.asarray(vals, dtype=np.float32)
        return {
            "median": float(np.median(a)),
            "p10": float(np.quantile(a, 0.10)),
            "p25": float(np.quantile(a, 0.25)),
            "p75": float(np.quantile(a, 0.75)),
            "p90": float(np.quantile(a, 0.90)),
            "mean": float(np.mean(a)),
            "n": int(a.size),
        }

    retrieval_metrics = {
        "layer": layer,
        "split": split,
        "pair_mode": "calib_approx",
        "pairs": pairs,
        "gap_by_k": {str(int(k)): _summ(gap_pool[int(k)]) for k in ks},
    }
    dump_json(rp.run_dir() / "retrieval_metrics.json", retrieval_metrics)

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()}")
    return


if __name__ == "__main__":
    raise RuntimeError("Do not run this file directly. Use scripts/run.py")
