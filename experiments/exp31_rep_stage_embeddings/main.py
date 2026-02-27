# experiments/exp31_rep_stage_embeddings/main.py
"""Compute representation geometry metrics (CKA / Effective Dimension).

Role (paper / pipeline):
  - Consume *features* artifacts (produced by exp30) and compute analysis tables.
  - Produce *analysis* artifact only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    """Linear CKA (consecutive ckpts)."""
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
    """Resolve exp30 summary.json path.

    Preferred: upstream_exp30.run_dir (absolute or relative).
    Fallback: output_root/exp_name/run_name.
    """
    run_dir = str(up.get("run_dir", "")).strip()
    if run_dir:
        rd = Path(run_dir)
    else:
        out = Path(str(up.get("output_root", "results")))
        exp = str(up.get("exp_name", "exp30_rep_compute"))
        rn = str(up.get("run_name", "extract_embeddings"))
        rd = out / exp / rn
    return rd / "summary.json"


def _auto_find_latest_exp30_summary(output_root: str) -> Optional[Path]:
    """Best-effort resolver when analysis.upstream_exp30 isn't provided.

    We search for <output_root>/exp30_rep_compute/*/summary.json and pick the most
    recently modified one. This is intended for interactive workflows
    where users often run exp30 then exp31 back-to-back without wiring overrides.
    """
    root = Path(output_root) / "exp30_rep_compute"
    if not root.exists():
        return None
    candidates = list(root.glob("*/summary.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _atomic_prepare_analysis_tmp_dir(store: Any, analysis_id: str) -> Path:
    """Write analysis artifacts atomically to avoid partial outputs.

    If a prior run left a partial final directory (missing manifest.json), it is
    removed. New outputs are written into a temp dir and renamed into place on
    success.
    """
    final_dir = store.analysis_dir(analysis_id)
    if final_dir.exists() and not (final_dir / "manifest.json").exists():
        shutil.rmtree(final_dir)

    tmp_dir = final_dir.with_name(final_dir.name + f".tmp-{uuid.uuid4().hex[:8]}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir


def _build_runs_from_exp30_summary(
    summary: Dict[str, Any],
    *,
    layers: List[str],
    split: str,
) -> List[Dict[str, Any]]:
    """Convert exp30 summary.json into analysis.runs structure."""
    available_splits = [str(x) for x in summary.get("splits", [])]
    if available_splits and split not in available_splits:
        raise ValueError(f"Requested split='{split}' not found in exp30 summary.splits={available_splits}")

    extracted = summary.get("extracted", [])
    if not extracted:
        raise ValueError("exp30 summary has no 'extracted' entries")

    # group by ckpt
    by_ckpt: Dict[str, Dict[str, Any]] = {}
    for e in extracted:
        layer = str(e.get("layer"))
        if layer not in layers:
            continue
        ckpt = str(e.get("ckpt"))
        step = int(e.get("step", -1))
        feat_id = str(e.get("feat_id"))
        d = by_ckpt.setdefault(ckpt, {"ckpt": ckpt, "step": step, "feat_ids": {}})
        d["step"] = step
        d["feat_ids"][layer] = feat_id

    ckpt_items = list(by_ckpt.values())
    if not ckpt_items:
        raise ValueError("No matching extracted entries for requested layers")

    # ensure all requested layers exist for each ckpt
    missing = []
    for item in ckpt_items:
        feat_ids = item["feat_ids"]
        for ly in layers:
            if ly not in feat_ids:
                missing.append((item["ckpt"], ly))
    if missing:
        ex = ", ".join([f"{c}:{l}" for c, l in missing[:10]])
        raise ValueError(f"exp30 summary missing feat_ids for some (ckpt, layer): {ex} (and {max(0, len(missing)-10)} more)")

    # sort ckpts by step then name
    ckpt_items.sort(key=lambda x: (int(x.get("step", -1)), str(x.get("ckpt"))))

    run_name = str(summary.get("pretrain_run_name", "run"))
    return [{"name": run_name, "ckpts": ckpt_items}]


def run(cfg: Dict[str, Any]) -> None:
    exp_name = str(cfg.get("exp_name", "exp31_rep_stage_embeddings"))
    run_name = str(cfg.get("run_name", "rep_metrics"))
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

    analysis = cfg.get("analysis", {}) or {}
    split = str(analysis.get("split", "val"))
    layers = [str(x) for x in analysis.get("layers", ["stage1", "stage2", "stage3", "stage4"]) ]

    # Preferred: derive analysis.runs from a specified exp30 run.
    # This keeps scripts thin while keeping dependency explicit in config/override.
    runs = analysis.get("runs", None)
    upstream = analysis.get("upstream_exp30", None)
    exp30_summary_path: Optional[Path] = None
    exp30_summary_hash: Optional[str] = None
    exp30_run_dir: Optional[str] = None

    if not runs:
        # If upstream isn't specified, try to infer
        # the latest exp30 run under the same output_root.
        if not upstream:
            exp30_summary_path = _auto_find_latest_exp30_summary(str(cfg.get("output_root", "results")))
            if exp30_summary_path is None:
                raise ValueError(
                    "analysis.runs must be provided OR analysis.upstream_exp30 must be set. "
                    "See experiments/exp31_rep_stage_embeddings/config.yaml"
                )
            upstream = {"run_dir": str(exp30_summary_path.parent)}
        else:
            # Allow passing a short-hand string (run_name) via overrides, e.g.
            #   --override analysis.upstream_exp30="exp30_run_name"
            # In that case, resolve against the current output_root.
            if isinstance(upstream, str):
                upstream = {
                    "output_root": str(cfg.get("output_root", "results")),
                    "exp_name": "exp30_rep_compute",
                    "run_name": upstream,
                }
            elif not isinstance(upstream, dict):
                raise TypeError(
                    "analysis.upstream_exp30 must be a mapping with run_dir/run_name, or a string run_name"
                )
            exp30_summary_path = _resolve_exp30_summary_path(upstream)

        if exp30_summary_path is None or not exp30_summary_path.exists():
            raise FileNotFoundError(f"exp30 summary.json not found: {exp30_summary_path}")

        exp30_run_dir = str(exp30_summary_path.parent)
        exp30_summary_hash = _sha1_file(exp30_summary_path)
        exp30_summary = json.loads(exp30_summary_path.read_text(encoding="utf-8"))
        runs = _build_runs_from_exp30_summary(exp30_summary, layers=layers, split=split)

    analysis_spec = {
        "kind": "fig2_rep_tables",
        "split": split,
        "layers": layers,
        "runs": runs,
    }
    if exp30_summary_path is not None:
        analysis_spec["upstream_exp30"] = {
            "run_dir": exp30_run_dir,
            "summary_path": str(exp30_summary_path),
            "summary_sha1": exp30_summary_hash,
        }
    analysis_id = stable_hash_id(analysis_spec, prefix="ana")

    # Write atomically to avoid half-written analysis artifacts.
    ana_tmp = _atomic_prepare_analysis_tmp_dir(store, analysis_id)
    tables_dir = ana_tmp / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {"analysis_id": analysis_id, "analysis_spec": analysis_spec, "runs": []}

    for run_item in runs:
        run_name_in = str(run_item.get("name", "run"))
        ckpts = run_item.get("ckpts", [])
        if not ckpts:
            raise ValueError(f"analysis.runs[].ckpts is empty for run={run_name_in}")

        # ckpts: list of {ckpt, step, feat_ids_by_layer}
        ed_rows: List[Dict[str, Any]] = []
        cka_rows: List[Dict[str, Any]] = []

        # load features into memory per layer (per ckpt)
        feats: Dict[str, List[np.ndarray]] = {ly: [] for ly in layers}
        steps: List[int] = []
        ckpt_names: List[str] = []

        for ck in ckpts:
            ckpt_name = str(ck["ckpt"])
            ckpt_names.append(ckpt_name)
            steps.append(int(ck.get("step", -1)))
            by_layer = ck.get("feat_ids", {})
            for ly in layers:
                feat_id = str(by_layer[ly])
                batch = feat_store.get(feat_id, split)
                if batch is None:
                    raise FileNotFoundError(f"feature missing: feat_id={feat_id} split={split}")
                feats[ly].append(_to_np(batch.X))

        steps_arr = np.asarray(steps, dtype=int)

        for ly in layers:
            for ckpt_name, step, X in zip(ckpt_names, steps_arr, feats[ly]):
                ed = effective_dimension_participation_ratio(X)
                ed_rows.append(
                    {
                        "run": run_name_in,
                        "layer": ly,
                        "ckpt": ckpt_name,
                        "step": int(step),
                        "ed_pr": float(ed),
                        "n": int(X.shape[0]),
                        "d": int(X.shape[1]),
                        "split": split,
                    }
                )

        for ly in layers:
            for i in range(len(ckpt_names) - 1):
                X = feats[ly][i]
                Y = feats[ly][i + 1]
                cka = linear_cka(X, Y)
                cka_rows.append(
                    {
                        "run": run_name_in,
                        "layer": ly,
                        "ckpt_a": ckpt_names[i],
                        "ckpt_b": ckpt_names[i + 1],
                        "step_a": int(steps_arr[i]),
                        "step_b": int(steps_arr[i + 1]),
                        "cka": float(cka),
                        "split": split,
                    }
                )

        ed_csv = tables_dir / f"ed_pr.{run_name_in}.{split}.csv"
        with ed_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ed_rows[0].keys()))
            w.writeheader()
            w.writerows(ed_rows)

        cka_csv = tables_dir / f"cka_consecutive.{run_name_in}.{split}.csv"
        with cka_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(cka_rows[0].keys()))
            w.writeheader()
            w.writerows(cka_rows)

        manifest["runs"].append(
            {
                "run": run_name_in,
                "n_ckpts": len(ckpts),
                "ed_csv": str(Path("tables") / ed_csv.name),
                "cka_csv": str(Path("tables") / cka_csv.name),
            }
        )

    store.write_manifest(ana_tmp / "manifest.json", manifest)
    # Rename temp -> final only after everything is written.
    ana_dir = store.analysis_dir(analysis_id)
    if ana_dir.exists():
        # If an existing complete artifact exists, keep it.
        if not (ana_dir / "manifest.json").exists():
            shutil.rmtree(ana_dir)
        else:
            # Leave as-is and discard temp.
            shutil.rmtree(ana_tmp)
            ana_tmp = None
    if ana_tmp is not None:
        shutil.move(str(ana_tmp), str(ana_dir))

    dump_json(rp.run_dir() / "analysis_pointer.json", {"analysis_id": analysis_id, "analysis_dir": str(ana_dir)})
    dump_json(rp.summary_path(), manifest)

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()} | analysis_id={analysis_id}")


if __name__ == "__main__":
    raise RuntimeError("Do not run directly. Use scripts/run.py")
