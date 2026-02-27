# experiments/exp30_rep_compute/main.py
"""Extract and cache stage-wise embeddings.

Role (paper / pipeline):
  - Produce *features* artifacts only.
  - No CKA/ED computation here.

This experiment intentionally mirrors the split/dataset handling of exp20 so that
all downstream analyses are guaranteed to use the same (dataset_id, split_id).
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.data import DatasetSpec, build_probe_loaders_from_indices, make_or_load_split_indices
from path_ssl_stability.features import (
    ArtifactFeatureStore,
    ensure_features_cached_artifact,
    infer_step,
    resolve_ckpts,
)
from path_ssl_stability.ids import make_dataset_id, make_feat_id
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.splits import ensure_split_indices
from path_ssl_stability.utils import set_seed


def _resolve_pretrain_ckpt_dir(cfg: Dict[str, Any]) -> Tuple[str, Path, str]:
    """Resolve (pretrain_id, ckpt_dir, run_name).

    Kept consistent with exp20.
    """
    p = cfg["pretrain"]
    exp_name = str(p.get("exp_name", "exp10_center_pretrain"))
    root = Path(str(p["root"]))
    strict = bool(cfg.get("strict", False))

    run_name = str(p.get("run_name", "")).strip()
    if not run_name:
        if strict:
            raise KeyError("Strict mode: pretrain.run_name must be specified.")
        regime = str(p["regime"])
        seed = int(p["seed"])
        init_mode = str(p.get("init_mode", "scratch")).lower()
        run_name = f"{regime}_{init_mode}_seed{seed}"

    ckpt_dir = root / exp_name / run_name / str(p.get("ckpt_subdir", "ckpts"))
    pretrain_id = f"{exp_name}/{run_name}"
    return pretrain_id, ckpt_dir, run_name


def run(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    device = str(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    exp_name = str(cfg.get("exp_name", "exp30_rep_compute"))
    run_name = str(cfg.get("run_name", "extract_embeddings"))
    add_ts = bool(cfg.get("append_timestamp", False))

    rp = RunPaths.build(str(cfg.get("output_root", "results")), exp_name, run_name, add_timestamp=add_ts)
    rp.run_dir().mkdir(parents=True, exist_ok=True)
    dump_yaml(rp.config_snapshot_path(), cfg)

    dump_json(
        rp.meta_path(),
        {
            "device": device,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "seed": seed,
        },
    )

    # -------------------------
    # dataset + split indices (artifact-backed)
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
    dataset_id = str(ds_cfg.get("dataset_id") or "").strip() or make_dataset_id(ds_cfg)

    store = maybe_store_from_cfg(cfg)

    split_spec = dict(
        dataset_id=dataset_id,
        img_size=img_size,
        indices_seed=int(ds_cfg.get("indices_seed", seed)),
        n_samples=int(ds_cfg.get("n_samples", 3000)),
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

    loaders_all = build_probe_loaders_from_indices(
        dataset_spec=dataset_spec,
        img_size=img_size,
        batch_size=int(ds_cfg.get("batch_size", 256)),
        num_workers=int(ds_cfg.get("num_workers", 2)),
        indices=indices,
    )

    splits = [str(x) for x in ds_cfg.get("splits", ["val"]) ]
    loaders = {k: v for k, v in loaders_all.items() if k in splits}
    if not loaders:
        raise ValueError(f"No loaders for requested splits={splits}. Available={list(loaders_all.keys())}")

    # -------------------------
    # ckpts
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

    # -------------------------
    # embedding extraction (artifact-backed)
    # -------------------------
    emb_cfg = cfg.get("embedding", {}) or {}
    layers = [str(x) for x in emb_cfg.get("layers", ["stage1", "stage2", "stage3", "stage4"]) ]
    dtype = str(emb_cfg.get("dtype", "fp16"))
    cache_policy = str(emb_cfg.get("cache_policy", "use"))  # use|refresh

    feat_store = ArtifactFeatureStore(store)

    extracted = []
    for ckpt_path in ckpts:
        ckpt_name = ckpt_path.name
        step = infer_step(ckpt_path)
        for layer in layers:
            feat_id = make_feat_id(
                dataset_id=dataset_id,
                split_id=split_id,
                pretrain_id=pretrain_id,
                ckpt_name=ckpt_name,
                layer=layer,
                dtype=dtype,
            )
            ensure_features_cached_artifact(
                feat_store,
                feat_id=feat_id,
                ckpt_path=ckpt_path,
                loaders=loaders,
                device=device,
                layer=layer,
                dtype=dtype,
                cache_policy=cache_policy,
                manifest={
                    "dataset_id": dataset_id,
                    "split_id": split_id,
                    "indices_hash": indices_hash,
                    "pretrain_id": pretrain_id,
                    "pretrain_run_name": pretrain_run_name,
                    "ckpt_name": ckpt_name,
                    "ckpt_step": int(step),
                    "layer": layer,
                    "dtype": dtype,
                    "splits": list(loaders.keys()),
                },
            )
            extracted.append({"feat_id": feat_id, "ckpt": ckpt_name, "step": int(step), "layer": layer})

    dump_json(
        rp.summary_path(),
        {
            "dataset_id": dataset_id,
            "split_id": split_id,
            "indices_hash": indices_hash,
            "pretrain_id": pretrain_id,
            "pretrain_run_name": pretrain_run_name,
            "ckpt_dir": str(ckpt_dir),
            "n_ckpts": len(ckpts),
            "layers": layers,
            "dtype": dtype,
            "splits": list(loaders.keys()),
            "extracted": extracted,
        },
    )

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()} | features cached for {len(extracted)} entries")


if __name__ == "__main__":
    raise RuntimeError("Do not run directly. Use scripts/run.py")
