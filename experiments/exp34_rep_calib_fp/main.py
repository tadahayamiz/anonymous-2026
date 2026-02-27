# experiments/exp34_rep_calib_fp/main.py
"""Calibration baselines for Fig2 (fp16 vs fp32).

Role (paper / pipeline):
  - Pair two exp30_rep_compute runs that differ only in feature dtype.
  - Compute per-stage CKA(fp16, fp32) at identical checkpoints.
  - Compute per-stage ED(PR) for each dtype and relative error.
  - Produce an *analysis* artifact consumed by exp91_plot_fig2 for overlay.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.features import ArtifactFeatureStore
from path_ssl_stability.ids import stable_hash_id
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.utils import set_seed


def _to_np(x: torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        arr = x.numpy()
    else:
        arr = np.asarray(x)
    if arr.dtype == np.float16:
        arr = arr.astype(np.float32, copy=False)
    return arr


def effective_dimension_participation_ratio(X: np.ndarray) -> float:
    """Effective dimension by participation ratio."""
    X = np.asarray(X, dtype=np.float32)
    Xc = X - X.mean(axis=0, keepdims=True)
    n = Xc.shape[0]
    if n <= 1:
        return float("nan")
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    lam = (s**2) / max(1, (n - 1))
    num = (lam.sum() ** 2)
    den = (lam**2).sum()
    if den == 0:
        return 0.0
    return float(num / den)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA."""
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"CKA requires same n. got {X.shape} vs {Y.shape}")

    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    XtY = Xc.T @ Yc
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc

    num = (XtY**2).sum()
    den = np.sqrt((XtX**2).sum()) * np.sqrt((YtY**2).sum())
    if den == 0:
        return 0.0
    return float(num / den)


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_exp30_summary_path(up: Dict[str, Any]) -> Path:
    run_dir = str(up.get("run_dir", "")).strip()
    if run_dir:
        rd = Path(run_dir)
    else:
        out = Path(str(up.get("output_root", "results")))
        exp = str(up.get("exp_name", "exp30_rep_compute"))
        rn = str(up.get("run_name", "extract_embeddings"))
        rd = out / exp / rn
    return rd / "summary.json"


def _build_ckpt_index(summary: Dict[str, Any], *, layers: List[str], split: str) -> Dict[int, Dict[str, Any]]:
    """Return mapping: step -> {ckpt, step, feat_ids{layer->id}} for all layers."""
    available_splits = [str(x) for x in summary.get("splits", [])]
    if available_splits and split not in available_splits:
        raise ValueError(f"Requested split='{split}' not found in exp30 summary.splits={available_splits}")

    extracted = summary.get("extracted", [])
    if not extracted:
        raise ValueError("exp30 summary has no 'extracted' entries")

    by_step: Dict[int, Dict[str, Any]] = {}
    for e in extracted:
        layer = str(e.get("layer"))
        if layer not in layers:
            continue
        ckpt = str(e.get("ckpt"))
        step = int(e.get("step", -1))
        feat_id = str(e.get("feat_id"))
        item = by_step.setdefault(step, {"ckpt": ckpt, "step": step, "feat_ids": {}})
        item["ckpt"] = ckpt
        item["feat_ids"][layer] = feat_id

    # filter steps that have all layers
    out: Dict[int, Dict[str, Any]] = {}
    for step, item in by_step.items():
        feat_ids = item["feat_ids"]
        if all(ly in feat_ids for ly in layers):
            out[int(step)] = item
    if not out:
        raise ValueError("No checkpoints with complete feat_ids for requested layers")
    return out


def _pick_steps(steps: List[int], *, ckpt_steps: List[int], n_ckpts: int) -> List[int]:
    steps = sorted({int(s) for s in steps})
    if ckpt_steps:
        want = [int(s) for s in ckpt_steps]
        have = sorted([s for s in want if s in set(steps)])
        if not have:
            raise ValueError(f"None of ckpt_steps exist in available steps. want={want[:10]} avail={steps[:10]}...")
        return have
    if n_ckpts <= 0:
        raise ValueError("calib.n_ckpts must be >= 1 when calib.ckpt_steps is empty")
    if len(steps) <= n_ckpts:
        return steps
    # evenly spaced indices across sorted steps
    idx = np.linspace(0, len(steps) - 1, num=n_ckpts, dtype=int)
    return [steps[int(i)] for i in idx]


def run(cfg: Dict[str, Any]) -> None:
    exp_name = str(cfg.get("exp_name", "exp34_rep_calib_fp"))
    run_name = str(cfg.get("run_name", "calib_fp"))
    add_ts = bool(cfg.get("append_timestamp", False))

    rp = RunPaths.build(str(cfg.get("output_root", "results")), exp_name, run_name, add_timestamp=add_ts)
    rp.run_dir().mkdir(parents=True, exist_ok=True)
    dump_yaml(rp.config_snapshot_path(), cfg)

    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    dump_json(
        rp.meta_path(),
        {"torch_version": torch.__version__, "platform": platform.platform(), "seed": seed},
    )

    store = maybe_store_from_cfg(cfg)
    feat_store = ArtifactFeatureStore(store)

    calib = cfg.get("calib", {}) or {}
    split = str(calib.get("split", "val"))
    layers = [str(x) for x in calib.get("layers", ["stage1", "stage2", "stage3", "stage4"])]
    ckpt_steps = [int(x) for x in (calib.get("ckpt_steps", []) or [])]
    n_ckpts = int(calib.get("n_ckpts", 5))

    up16 = dict(calib.get("upstream_exp30_fp16", {}) or {})
    up32 = dict(calib.get("upstream_exp30_fp32", {}) or {})
    p16 = _resolve_exp30_summary_path(up16)
    p32 = _resolve_exp30_summary_path(up32)
    if not p16.exists():
        raise FileNotFoundError(f"exp30(fp16) summary.json not found: {p16}")
    if not p32.exists():
        raise FileNotFoundError(f"exp30(fp32) summary.json not found: {p32}")

    s16_hash = _sha1_file(p16)
    s32_hash = _sha1_file(p32)

    s16 = json.loads(p16.read_text(encoding="utf-8"))
    s32 = json.loads(p32.read_text(encoding="utf-8"))

    idx16 = _build_ckpt_index(s16, layers=layers, split=split)
    idx32 = _build_ckpt_index(s32, layers=layers, split=split)

    common_steps = sorted(set(idx16.keys()) & set(idx32.keys()))
    if not common_steps:
        raise ValueError("No common checkpoint steps found between fp16 and fp32 exp30 summaries")

    pick = _pick_steps(common_steps, ckpt_steps=ckpt_steps, n_ckpts=n_ckpts)

    analysis_spec = {
        "kind": "fig2_calib_fp16_fp32",
        "split": split,
        "layers": layers,
        "picked_steps": pick,
        "upstream_exp30_fp16": {"run_dir": str(p16.parent), "summary_sha1": s16_hash},
        "upstream_exp30_fp32": {"run_dir": str(p32.parent), "summary_sha1": s32_hash},
    }
    analysis_id = stable_hash_id(analysis_spec, prefix="ana")
    ana_dir = store.analysis_dir(analysis_id)
    tables_dir = ana_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-ckpt rows.
    cka_rows: List[Dict[str, Any]] = []
    ed_rows: List[Dict[str, Any]] = []

    # Preload and compute.
    for step in pick:
        item16 = idx16[int(step)]
        item32 = idx32[int(step)]
        ckpt16 = str(item16["ckpt"])
        ckpt32 = str(item32["ckpt"])
        for ly in layers:
            fid16 = str(item16["feat_ids"][ly])
            fid32 = str(item32["feat_ids"][ly])
            b16 = feat_store.get(fid16, split)
            b32 = feat_store.get(fid32, split)
            if b16 is None:
                raise FileNotFoundError(f"feature missing: fp16 feat_id={fid16} split={split}")
            if b32 is None:
                raise FileNotFoundError(f"feature missing: fp32 feat_id={fid32} split={split}")

            X16 = _to_np(b16.X)
            X32 = _to_np(b32.X)
            cka = linear_cka(X16, X32)
            ed16 = effective_dimension_participation_ratio(X16)
            ed32 = effective_dimension_participation_ratio(X32)
            rel = float("nan")
            if np.isfinite(ed32) and ed32 != 0:
                rel = float(abs(ed16 - ed32) / abs(ed32))

            cka_rows.append(
                {
                    "layer": ly,
                    "step": int(step),
                    "ckpt_fp16": ckpt16,
                    "ckpt_fp32": ckpt32,
                    "cka_fp16_fp32": float(cka),
                    "n": int(X16.shape[0]),
                    "d": int(X16.shape[1]),
                    "split": split,
                }
            )
            ed_rows.append(
                {
                    "layer": ly,
                    "step": int(step),
                    "ckpt_fp16": ckpt16,
                    "ckpt_fp32": ckpt32,
                    "ed_pr_fp16": float(ed16),
                    "ed_pr_fp32": float(ed32),
                    "ed_relerr": float(rel),
                    "n": int(X16.shape[0]),
                    "d": int(X16.shape[1]),
                    "split": split,
                }
            )

    cka_csv = tables_dir / f"calib_cka_fp16_fp32.{split}.csv"
    with cka_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cka_rows[0].keys()))
        w.writeheader()
        w.writerows(cka_rows)

    ed_csv = tables_dir / f"calib_ed_fp16_fp32.{split}.csv"
    with ed_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ed_rows[0].keys()))
        w.writeheader()
        w.writerows(ed_rows)

    # Per-stage summary for plotting (band + annotation).
    stages: Dict[str, Dict[str, float]] = {}
    for ly in layers:
        cka_vals = [r["cka_fp16_fp32"] for r in cka_rows if r["layer"] == ly]
        rel_vals = [r["ed_relerr"] for r in ed_rows if r["layer"] == ly and np.isfinite(r["ed_relerr"])]
        cka_mean = float(np.mean(cka_vals))
        cka_std = float(np.std(cka_vals, ddof=0))
        rel_mean = float(np.mean(rel_vals)) if rel_vals else float("nan")
        rel_std = float(np.std(rel_vals, ddof=0)) if rel_vals else float("nan")
        stages[str(ly)] = {
            "cka_mean": cka_mean,
            "cka_std": cka_std,
            "ed_relerr_mean": rel_mean,
            "ed_relerr_std": rel_std,
            "n_ckpts": int(len(cka_vals)),
        }

    calib_summary = {
        "analysis_id": analysis_id,
        "analysis_spec": analysis_spec,
        "split": split,
        "picked_steps": pick,
        "stages": stages,
    }
    calib_summary_path = ana_dir / "calib_summary.json"
    calib_summary_path.write_text(json.dumps(calib_summary, indent=2), encoding="utf-8")

    manifest = {
        "analysis_id": analysis_id,
        "analysis_spec": analysis_spec,
        "tables": {"cka_csv": str(cka_csv), "ed_csv": str(ed_csv)},
        "calib_summary_path": str(calib_summary_path),
    }
    store.write_manifest(ana_dir / "manifest.json", manifest)
    dump_json(rp.run_dir() / "analysis_pointer.json", {"analysis_id": analysis_id, "analysis_dir": str(ana_dir)})
    dump_json(rp.summary_path(), manifest)

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()} | analysis_id={analysis_id}")


if __name__ == "__main__":
    raise RuntimeError("Do not run directly. Use scripts/run.py")
