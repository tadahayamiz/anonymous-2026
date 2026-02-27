# src/path_ssl_stability/analysis/fig1.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Fig1Config:
    metric: str = "auc"
    split: str = "test"
    # which probe types to plot (values in probe_type_inferred column)
    probe_order: Tuple[str, ...] = ("ridge", "knn_cosine")
    # which regimes to plot
    regime_order: Tuple[str, ...] = ("small", "large")
    # output formats
    fmt_pdf: bool = True
    fmt_png: bool = True
    dpi: int = 200


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _filter_curves(
    df: pd.DataFrame,
    cfg: Fig1Config,
) -> pd.DataFrame:
    out = df.copy()
    # expected columns: probe_type_inferred, regime, ckpt_step, value_mean, value_std, n
    out["probe_type_inferred"] = out["probe_type_inferred"].astype(str)
    out["regime"] = out["regime"].astype(str)
    out = out[out["probe_type_inferred"].isin(cfg.probe_order)]
    out = out[out["regime"].isin(cfg.regime_order)]
    # ckpt_step can be float/str if pandas; coerce
    out["ckpt_step"] = pd.to_numeric(out["ckpt_step"], errors="coerce")
    out = out.dropna(subset=["ckpt_step", "value_mean"])
    return out


def _savefig(out_dir: Path, stem: str, cfg: Fig1Config) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    if cfg.fmt_pdf:
        p = out_dir / f"{stem}.pdf"
        plt.savefig(p, bbox_inches="tight")
        paths["pdf"] = p
    if cfg.fmt_png:
        p = out_dir / f"{stem}.png"
        plt.savefig(p, bbox_inches="tight", dpi=cfg.dpi)
        paths["png"] = p
    return paths


def plot_fig1a_curves(
    curves_test_csv: Path,
    out_dir: Path,
    cfg: Fig1Config,
    title: Optional[str] = None,
) -> Dict[str, Path]:
    """
    Fig1A: Test metric vs ckpt_step with error bars (std across seeds)
    Facet by regime (small/large). Lines by probe_type.
    """
    _ensure_dir(out_dir)
    df = _read_csv(curves_test_csv)
    df = _filter_curves(df, cfg)

    # one figure with 2 panels (small/large)
    ncols = len(cfg.regime_order)
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), sharey=True)
    if ncols == 1:
        axes = [axes]

    for ax, regime in zip(axes, cfg.regime_order):
        sub = df[df["regime"] == regime].copy()

        for probe in cfg.probe_order:
            s = sub[sub["probe_type_inferred"] == probe].sort_values("ckpt_step")
            if s.empty:
                continue
            x = s["ckpt_step"].to_numpy()
            y = s["value_mean"].to_numpy()
            yerr = s["value_std"].to_numpy() if "value_std" in s.columns else None

            ax.plot(x, y, label=probe)
            if yerr is not None:
                ax.fill_between(x, y - yerr, y + yerr, alpha=0.2)

        ax.set_xlabel("Checkpoint step")
        ax.set_title(f"{regime}")
        ax.grid(True, alpha=0.2)

    axes[0].set_ylabel(f"{cfg.split} {cfg.metric.upper()}")
    if title:
        fig.suptitle(title)

    axes[-1].legend(loc="best")
    paths = _savefig(out_dir, f"fig1A_{cfg.split}_{cfg.metric}_curves", cfg)
    plt.close(fig)
    return paths


def plot_fig1b_agreement(
    agreement_csv: Path,
    out_dir: Path,
    cfg: Fig1Config,
    title: Optional[str] = None,
) -> Dict[str, Path]:
    """
    Fig1B: Ridge-KNN agreement on test.
    Default: per-step delta (ridge - knn) curves for each regime.
    agreement_csv is produced by exp02_summary.ridge_knn_agreement()
    """
    _ensure_dir(out_dir)
    df = _read_csv(agreement_csv)

    # infer columns for ridge/knn means
    cols = set(df.columns)
    ridge_col = "ridge" if "ridge" in cols else None
    knn_col = "knn_cosine" if "knn_cosine" in cols else ("knn" if "knn" in cols else None)
    if ridge_col is None or knn_col is None:
        # fallback to precomputed delta if present
        if "ridge_minus_knn" not in cols:
            raise ValueError(f"agreement_csv does not contain ridge/knn columns. got={sorted(cols)}")

    df["regime"] = df["regime"].astype(str) if "regime" in df.columns else "all"
    df["ckpt_step"] = pd.to_numeric(df["ckpt_step"], errors="coerce")
    df = df.dropna(subset=["ckpt_step"])

    ncols = len(cfg.regime_order)
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), sharey=True)
    if ncols == 1:
        axes = [axes]

    for ax, regime in zip(axes, cfg.regime_order):
        sub = df[df["regime"] == regime].sort_values("ckpt_step").copy()
        if sub.empty:
            continue

        if "ridge_minus_knn" in sub.columns:
            delta = sub["ridge_minus_knn"].to_numpy()
        else:
            delta = (sub[ridge_col] - sub[knn_col]).to_numpy()

        ax.plot(sub["ckpt_step"].to_numpy(), delta)
        ax.axhline(0.0, linestyle="--", linewidth=1)
        ax.set_xlabel("Checkpoint step")
        ax.set_title(f"{regime}")
        ax.grid(True, alpha=0.2)

    axes[0].set_ylabel("Ridge − kNN (mean)")
    if title:
        fig.suptitle(title)

    paths = _savefig(out_dir, f"fig1B_{cfg.split}_{cfg.metric}_ridge_minus_knn", cfg)
    plt.close(fig)
    return paths


def plot_fig1c_stability(
    curves_test_csv: Path,
    out_dir: Path,
    cfg: Fig1Config,
    title: Optional[str] = None,
) -> Dict[str, Path]:
    """
    Fig1C: Stability (std across seeds) vs ckpt_step.
    Lines by probe_type. Facet by regime.
    """
    _ensure_dir(out_dir)
    df = _read_csv(curves_test_csv)
    df = _filter_curves(df, cfg)

    if "value_std" not in df.columns:
        raise ValueError("curves csv missing value_std. Did you compute std in summarize_curves()?")

    ncols = len(cfg.regime_order)
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), sharey=True)
    if ncols == 1:
        axes = [axes]

    for ax, regime in zip(axes, cfg.regime_order):
        sub = df[df["regime"] == regime].copy()
        for probe in cfg.probe_order:
            s = sub[sub["probe_type_inferred"] == probe].sort_values("ckpt_step")
            if s.empty:
                continue
            ax.plot(s["ckpt_step"].to_numpy(), s["value_std"].to_numpy(), label=probe)

        ax.set_xlabel("Checkpoint step")
        ax.set_title(f"{regime}")
        ax.grid(True, alpha=0.2)

    axes[0].set_ylabel(f"{cfg.split} {cfg.metric.upper()} (std across seeds)")
    if title:
        fig.suptitle(title)

    axes[-1].legend(loc="best")
    paths = _savefig(out_dir, f"fig1C_{cfg.split}_{cfg.metric}_stability", cfg)
    plt.close(fig)
    return paths
