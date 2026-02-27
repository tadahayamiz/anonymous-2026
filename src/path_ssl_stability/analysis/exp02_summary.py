# src/path_ssl_stability/analysis/exp02_summary.py
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd


EXP02_DEFAULT_EXPS = ("exp02a_ridge_probe", "exp02b_knn_probe")


@dataclass(frozen=True)
class Exp02Paths:
    output_root: Path  # e.g., results
    exps: Tuple[str, ...] = EXP02_DEFAULT_EXPS


def _find_metrics_csvs(output_root: Path, exp_name: str) -> list[Path]:
    exp_dir = output_root / exp_name
    if not exp_dir.exists():
        return []
    return sorted(exp_dir.rglob("metrics.csv"))


def _parse_pretrain_id(pretrain_id: str) -> Dict[str, Optional[str]]:
    """
    pretrain_id examples (from your code):
      - "small/20260119_045658_small_seed0"
      - "large/20260118_144000_large_seed1"
    """
    out: Dict[str, Optional[str]] = {"regime": None, "seed": None, "run_name": None}
    if not isinstance(pretrain_id, str):
        return out

    # split "small/<runname>"
    if "/" in pretrain_id:
        regime, run = pretrain_id.split("/", 1)
        out["regime"] = regime
        out["run_name"] = run
    else:
        out["run_name"] = pretrain_id

    # find "..._seed(\d+)"
    m = re.search(r"_seed(\d+)", pretrain_id)
    if m:
        out["seed"] = m.group(1)
    return out


def _infer_probe_type(exp_name: str, df: pd.DataFrame) -> str:
    # prefer explicit column
    if "probe_type" in df.columns and df["probe_type"].notna().any():
        v = df["probe_type"].dropna().astype(str).unique()
        return v[0] if len(v) else exp_name

    # fallback by exp name
    if "ridge" in exp_name:
        return "ridge"
    if "knn" in exp_name:
        return "knn_cosine"
    return exp_name


def load_exp02_metrics(paths: Exp02Paths) -> pd.DataFrame:
    """
    Load and concatenate all metrics.csv from exp02a/exp02b under output_root.

    Expected columns (from your exp02 code):
      ckpt_step, split, metric, value, probe_seed, pretrain_id, ckpt_file, run_dir
    and optionally:
      probe_type, ridge_lambda, knn_k, knn_train_max, standardize, ...
    """
    rows = []
    for exp_name in paths.exps:
        for csv_path in _find_metrics_csvs(paths.output_root, exp_name):
            df = pd.read_csv(csv_path)
            df["exp_name"] = exp_name
            df["metrics_path"] = str(csv_path)

            # normalize types
            if "ckpt_step" in df.columns:
                df["ckpt_step"] = pd.to_numeric(df["ckpt_step"], errors="coerce").astype("Int64")
            if "value" in df.columns:
                df["value"] = pd.to_numeric(df["value"], errors="coerce")

            # add parsed fields
            if "pretrain_id" in df.columns:
                parsed = df["pretrain_id"].astype(str).map(_parse_pretrain_id)
                df["regime"] = parsed.map(lambda d: d.get("regime"))
                df["pretrain_seed"] = parsed.map(lambda d: d.get("seed"))
                df["pretrain_run_name"] = parsed.map(lambda d: d.get("run_name"))

            # probe_type
            df["probe_type_inferred"] = _infer_probe_type(exp_name, df)

            rows.append(df)

    if not rows:
        raise FileNotFoundError(f"No exp02 metrics.csv found under: {paths.output_root}")

    out = pd.concat(rows, ignore_index=True)

    # keep only expected splits
    if "split" in out.columns:
        out = out[out["split"].isin(["train", "val", "test"])].copy()

    return out


def summarize_curves(
    df: pd.DataFrame,
    metric: str = "auc",
    split: str = "test",
    group_cols: Tuple[str, ...] = ("probe_type_inferred", "regime", "ckpt_step"),
) -> pd.DataFrame:
    """
    Produce mean/std across pretrain seeds per ckpt_step.

    group_cols default yields:
      probe_type × regime × step
    Aggregation across: pretrain_seed (and/or run_dir)
    """
    if "metric" in df.columns:
        df = df[df["metric"].astype(str).str.lower() == metric.lower()].copy()
    if "split" in df.columns:
        df = df[df["split"] == split].copy()

    # choose replicate unit: prefer pretrain_seed; fallback to run_dir
    replicate_col = "pretrain_seed" if "pretrain_seed" in df.columns else "run_dir"
    if replicate_col not in df.columns:
        replicate_col = "metrics_path"

    # first aggregate within replicate (in case duplicates exist)
    g1 = (
        df.groupby(list(group_cols) + [replicate_col], dropna=False)["value"]
        .mean()
        .reset_index()
    )

    # then aggregate across replicates
    g2 = (
        g1.groupby(list(group_cols), dropna=False)["value"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "value_mean", "std": "value_std", "count": "n"})
    )
    return g2


def ridge_knn_agreement(
    df: pd.DataFrame,
    metric: str = "auc",
    split: str = "test",
    by: Tuple[str, ...] = ("regime", "ckpt_step"),
) -> pd.DataFrame:
    """
    Compare ridge vs knn curves at each step.
    Output includes per-step difference and (optional) rank correlation material.
    """
    base = df.copy()
    if "metric" in base.columns:
        base = base[base["metric"].astype(str).str.lower() == metric.lower()]
    if "split" in base.columns:
        base = base[base["split"] == split]

    # reduce to mean across seeds first
    curves = summarize_curves(
        base,
        metric=metric,
        split=split,
        group_cols=("probe_type_inferred",) + by,
    )

    # pivot ridge/knn
    pv = curves.p = curves.pivot_table(
        index=list(by),
        columns="probe_type_inferred",
        values="value_mean",
        aggfunc="first",
    ).reset_index()

    # columns may vary; handle common names
    cols = set(pv.columns)
    ridge_col = "ridge" if "ridge" in cols else None
    knn_col = "knn_cosine" if "knn_cosine" in cols else ("knn" if "knn" in cols else None)

    if ridge_col and knn_col:
        pv["ridge_minus_knn"] = pv[ridge_col] - pv[knn_col]
    return pv


def save_summary_tables(
    df_all: pd.DataFrame,
    out_dir: Path,
    metric: str = "auc",
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    curves_test = summarize_curves(df_all, metric=metric, split="test")
    curves_val  = summarize_curves(df_all, metric=metric, split="val")
    curves_train= summarize_curves(df_all, metric=metric, split="train")

    agree = ridge_knn_agreement(df_all, metric=metric, split="test")

    p1 = out_dir / f"exp02_curves_test_{metric}.csv"
    p2 = out_dir / f"exp02_curves_val_{metric}.csv"
    p3 = out_dir / f"exp02_curves_train_{metric}.csv"
    p4 = out_dir / f"exp02_ridge_knn_agreement_test_{metric}.csv"

    curves_test.to_csv(p1, index=False)
    curves_val.to_csv(p2, index=False)
    curves_train.to_csv(p3, index=False)
    agree.to_csv(p4, index=False)

    return {"curves_test": p1, "curves_val": p2, "curves_train": p3, "agreement": p4}
