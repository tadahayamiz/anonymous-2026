# experiments/exp90_plot_fig1/main.py
from __future__ import annotations

import json
import platform
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch

# Ensure headless-friendly backend and avoid shared font-cache locks.
# Matplotlib may try to write under ~/.cache, which can deadlock in some CI envs.
_mpl_cfg = os.environ.get("MPLCONFIGDIR", None)
if not _mpl_cfg:
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    cfg_dir = tmp / "mplconfig_path_ssl_stability"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cfg_dir)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from path_ssl_stability.io import RunPaths, dump_json, dump_yaml


def _save_figure_multi(
    fig: Any,
    *,
    out_base: Path,
    formats: List[str],
    raster_dpi: int,
) -> List[Path]:
    """Save a figure in one or more formats.

    Args:
        fig: matplotlib figure
        out_base: output path without extension
        formats: e.g., ["svg"] or ["svg", "png"]
        raster_dpi: dpi used for raster formats only
    Returns:
        List of written paths.
    """

    outs: List[Path] = []
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fmt = str(fmt).strip().lower()
        if not fmt:
            continue
        out_path = out_base.with_suffix("." + fmt)
        save_kw = {"bbox_inches": "tight"}
        if fmt in {"png", "jpg", "jpeg", "tif", "tiff"}:
            save_kw["dpi"] = int(raster_dpi)
        fig.savefig(str(out_path), **save_kw)
        outs.append(out_path)
    return outs

def _expand_path(s: str) -> str:
    return os.path.expandvars(os.path.expanduser(s))

def _resolve_input_run_dirs(cfg: Dict[str, Any]) -> List[str]:
    """
    Accept either:
      A) input_run_dirs: [<run_dir>, ...]
      B) input_root: <root_dir>  + input_runs: [<run_name>, ...]
    All paths support ~ and env vars like $DRIVE_RESULTS_DIR.
    """
    if "input_run_dirs" in cfg and cfg["input_run_dirs"]:
        return [_expand_path(str(x)) for x in cfg["input_run_dirs"]]

    if "input_root" in cfg and "input_runs" in cfg and cfg["input_runs"]:
        root = Path(_expand_path(str(cfg["input_root"])))
        return [str(root / str(name)) for name in cfg["input_runs"]]

    if "input_run_dir" in cfg:
        return [_expand_path(str(cfg["input_run_dir"]))]

    raise ValueError(
        "Provide either `input_run_dirs` OR (`input_root` + `input_runs`)."
    )


def _load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _unwrap_metrics(metrics: dict) -> dict:
    """Accept both "flat" and "wrapped" retrieval_metrics.json.

    Newer pipelines may store a wrapper like:
      {"kind": "eval", "eval_id": ..., "eval_dir": ..., "payload": {...}}
    while older ones store payload at the top-level.
    """
    if isinstance(metrics, dict) and "payload" in metrics and isinstance(metrics["payload"], dict):
        return metrics["payload"]
    return metrics


def _steps_by_ckpt_name(ckpt_list_json: dict) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for rec in ckpt_list_json.get("selected", []):
        out[str(rec["name"])] = int(rec["step"])
    return out


def _idx_by_ckpt_name(ckpt_list_json: dict) -> Dict[str, int]:
    """0-based index of selected ckpts sorted by step."""
    sel = list(ckpt_list_json.get("selected", []))
    sel = sorted(sel, key=lambda r: int(r["step"]))
    return {str(r["name"]): i for i, r in enumerate(sel)}


def _load_plateau_step_from_ckpt_list(ckpt_list_json: dict) -> Optional[int]:
    """Load plateau_step from the corresponding exp10 run.

    ckpt_list.json produced by exp20 stores `ckpt_dir` pointing to
    .../exp10_ssl_pretrain/<run>/ckpts . We expect plateau.json to live in
    the parent directory (the pretrain run_dir).
    """
    ckpt_dir = ckpt_list_json.get("ckpt_dir", None)
    if not ckpt_dir:
        return None
    plateau_path = Path(str(ckpt_dir)).expanduser().resolve().parent / "plateau.json"
    if not plateau_path.exists():
        return None
    try:
        j = _load_json(plateau_path)
    except Exception:
        return None
    step = j.get("plateau_step", None)
    return int(step) if step is not None else None


def _nearest_selected_index(selected_steps: List[int], target_step: int) -> int:
    """Return index of selected_steps (sorted) nearest to target_step."""
    if not selected_steps:
        raise ValueError("selected_steps is empty")
    arr = np.asarray(selected_steps, dtype=np.int64)
    i = int(np.argmin(np.abs(arr - int(target_step))))
    return i


def _extract_series(
    metrics: dict,
    steps_by_name: Dict[str, int],
    idx_by_name: Dict[str, int],
    ref_idx: int,
    ks: List[int],
) -> Tuple[List[int], List[int], Dict[int, List[float]], Dict[int, List[float]]]:
    metrics = _unwrap_metrics(metrics)
    pairs = metrics.get("pairs", [])
    xs_abs: List[int] = []
    xs_rel_idx: List[int] = []
    jac = {k: [] for k in ks}
    spr = {k: [] for k in ks}

    for rec in pairs:
        # Tolerate ckpt keys that include a dtype suffix (e.g., "step_011200.pt::fp32").
        # Some calibration runs record pair endpoints with dtype-qualified names, while
        # ckpt_list/selected names are plain ckpt filenames.
        b_raw = str(rec["b"])
        b_key = b_raw
        if b_key not in steps_by_name and "::" in b_key:
            b_key = b_key.split("::", 1)[0]
        if b_key not in steps_by_name:
            raise KeyError(
                f"pair endpoint 'b' not found in ckpt list: {b_raw} (resolved={b_key}). "
                f"Example keys: {list(steps_by_name.keys())[:5]}"
            )

        xs_abs.append(int(steps_by_name[b_key]))
        # Integer offset: (index of b in selected) - (reference index)
        xs_rel_idx.append(int(idx_by_name[b_key]) - int(ref_idx))
        by_k = rec["by_k"]
        for k in ks:
            kk = str(k)
            jac[k].append(float(by_k[kk]["jaccard"]))
            spr[k].append(float(by_k[kk]["spearman"]))

    # sort by absolute step (keeps temporal order)
    order = np.argsort(np.array(xs_abs))
    xs_abs = [xs_abs[i] for i in order]
    xs_rel_idx = [xs_rel_idx[i] for i in order]
    for k in ks:
        jac[k] = [jac[k][i] for i in order]
        spr[k] = [spr[k][i] for i in order]
    return xs_abs, xs_rel_idx, jac, spr


def _align_by_x(
    all_xs: List[List[int]],
    all_ys: List[List[float]],
) -> Tuple[List[int], List[List[float]], np.ndarray]:
    """Align multiple runs by x.

    Production runs may have different selected ckpts across seeds (e.g., plateau-centered
    windows). In that case, we align on the intersection of x across runs.

    Returns:
      x_common (list[int])
      ys_aligned_by_run (list[list[float]]) in x_common order
      Y (n_runs, len(x_common)) float
    """
    if len(all_xs) != len(all_ys):
        raise ValueError("all_xs and all_ys must have same length")
    if not all_xs:
        raise ValueError("no runs")

    sets = [set(xs) for xs in all_xs]
    common = set.intersection(*sets) if sets else set()
    x_common = sorted(common)
    if not x_common:
        raise ValueError(
            "No common x across runs. This likely indicates incompatible ckpt selection. "
            "Consider using a larger overlap window or enforcing a shared ckpt list."
        )

    ys_aligned: List[List[float]] = []
    for xs, ys in zip(all_xs, all_ys):
        if len(xs) != len(ys):
            raise ValueError("x/y length mismatch within a run")
        m = {int(x): float(y) for x, y in zip(xs, ys)}
        ys_aligned.append([m[int(x)] for x in x_common])

    Y = np.array(ys_aligned, dtype=np.float32)
    return x_common, ys_aligned, Y


def _plot_mean_std_with_seeds(
    x: List[int],
    ys_by_run: List[List[float]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
    show_seeds: bool = True,
    dpi: int = 200,
    with_grid: bool = True,
    formats: List[str] | None = None,
):
    plt.figure()

    # seed lines
    if show_seeds:
        for ys in ys_by_run:
            plt.plot(x, ys, linewidth=1, alpha=0.35)

    # mean ± std
    Y = np.array(ys_by_run, dtype=np.float32)
    mean = Y.mean(axis=0)
    std = Y.std(axis=0)

    plt.plot(x, mean, linewidth=2.5)
    plt.fill_between(x, mean - std, mean + std, alpha=0.20)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    if with_grid:
        plt.grid(True)
    plt.tight_layout()
    _save_figure_multi(
        plt.gcf(),
        out_base=out_path.with_suffix(""),
        formats=list(formats) if formats is not None else ["svg"],
        raster_dpi=dpi,
    )
    plt.close()


def _ecdf_xy(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ECDF curve (x_sorted, y) for finite vals."""
    v = np.asarray(vals, dtype=np.float32)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    xs = np.sort(v)
    ys = (np.arange(xs.size, dtype=np.float32) + 1.0) / float(xs.size)
    return xs, ys


def _ecdf_on_grid(vals: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    """Evaluate ECDF(vals) on x_grid."""
    v = np.asarray(vals, dtype=np.float32)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.zeros_like(x_grid, dtype=np.float32)
    xs = np.sort(v)
    # For each x, count how many <= x
    c = np.searchsorted(xs, x_grid, side="right").astype(np.float32)
    return c / float(xs.size)


def _plot_ecdf_seed_band(
    values_by_run: List[List[float]],
    xlabel: str,
    title: str,
    out_path: Path,
    *,
    show_seeds: bool = True,
    seed_band: Tuple[float, float] = (0.25, 0.75),
    grid_size: int = 256,
    dpi: int = 200,
    with_grid: bool = True,
    style: Dict[str, Any] | None = None,
    subtitle: str | None = None,
    xlim: Tuple[float, float] | None = None,
    formats: List[str] | None = None,
):
    """Plot seed-aware ECDF.

    - thin lines: per-seed ECDF (optional)
    - thick line: pointwise median ECDF across seeds
    - band: pointwise quantile band across seeds (default IQR)
    """
    if not values_by_run:
        raise ValueError("values_by_run is empty")

    # Determine x-grid from pooled finite values.
    pooled = np.asarray([v for vs in values_by_run for v in vs], dtype=np.float32)
    pooled = pooled[np.isfinite(pooled)]
    if pooled.size == 0:
        raise ValueError("no finite values to plot")

    vmin = float(np.min(pooled))
    vmax = float(np.max(pooled))
    if vmin == vmax:
        # Expand a bit to make an axis
        eps = 1e-3
        vmin -= eps
        vmax += eps

    x_grid = np.linspace(vmin, vmax, int(grid_size), dtype=np.float32)

    F = np.stack([_ecdf_on_grid(np.asarray(vs, dtype=np.float32), x_grid) for vs in values_by_run], axis=0)
    med = np.median(F, axis=0)
    q_lo = np.quantile(F, seed_band[0], axis=0)
    q_hi = np.quantile(F, seed_band[1], axis=0)

    style = style or {}
    seed_color = style.get("seed_color", "#B0B0B0")
    seed_alpha = float(style.get("seed_alpha", 0.35))
    seed_lw = float(style.get("seed_lw", 1.0))
    med_color = style.get("median_color", None)
    med_alpha = float(style.get("median_alpha", 1.0))
    med_lw = float(style.get("median_lw", 2.8))
    med_ls = style.get("median_ls", "-")
    med_z = style.get("median_zorder", 3)
    band_alpha = float(style.get("band_alpha", 0.18))

    plt.figure()

    if show_seeds:
        for vs in values_by_run:
            xs, ys = _ecdf_xy(np.asarray(vs, dtype=np.float32))
            if xs.size:
                plt.plot(xs, ys, linewidth=seed_lw, alpha=seed_alpha, color=seed_color, zorder=1)

    plt.plot(x_grid, med, linewidth=med_lw, alpha=med_alpha, color=med_color, linestyle=med_ls, zorder=med_z)
    plt.fill_between(x_grid, q_lo, q_hi, alpha=band_alpha, color=(med_color or "#1f77b4"), zorder=2)

    plt.xlabel(xlabel)
    plt.ylabel("ECDF")
    if title:
        plt.title(title)
    if subtitle:
        ax = plt.gca()
        ax.text(
            0.99,
            0.99,
            subtitle,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            alpha=0.85,
        )
    if xlim is not None:
        plt.xlim(float(xlim[0]), float(xlim[1]))
    if with_grid:
        plt.grid(True)
    plt.tight_layout()
    _save_figure_multi(
        plt.gcf(),
        out_base=out_path.with_suffix(""),
        formats=list(formats) if formats is not None else ["svg"],
        raster_dpi=dpi,
    )
    plt.close()


def _plot_ecdf_overlay_groups(
    groups: List[Dict[str, Any]],
    xlabel: str,
    title: str,
    out_path: Path,
    *,
    seed_band: Tuple[float, float] = (0.25, 0.75),
    grid_size: int = 256,
    dpi: int = 200,
    with_grid: bool = True,
    style: Dict[str, Any] | None = None,
    subtitle: str | None = None,
    xlim: Tuple[float, float] | None = None,
    legend: Dict[str, Any] | None = None,
    formats: List[str] | None = None,
):
    """Overlay multiple ECDF groups (e.g., drift vs calibrations) in a single panel.

    Each group dict supports:
      - label (str): legend label
      - values_by_run (list[list[float]]): per-seed values
      - show_seeds (bool): draw thin per-seed ECDF lines
      - show_band (bool): draw seed quantile band (default IQR)
    """
    if not groups:
        raise ValueError("groups is empty")

    # Determine a shared x-grid from pooled finite values across all groups.
    pooled_list: List[float] = []
    for g in groups:
        vbr = g.get("values_by_run", [])
        pooled_list.extend([float(v) for vs in vbr for v in vs])
    pooled = np.asarray(pooled_list, dtype=np.float32)
    pooled = pooled[np.isfinite(pooled)]
    if pooled.size == 0:
        raise ValueError("no finite values to plot")

    vmin = float(np.min(pooled))
    vmax = float(np.max(pooled))
    if vmin == vmax:
        eps = 1e-3
        vmin -= eps
        vmax += eps
    x_grid = np.linspace(vmin, vmax, int(grid_size), dtype=np.float32)

    style = style or {}

    # Global defaults
    seed_color_default = style.get("seed_color", "#B0B0B0")
    seed_alpha_default = float(style.get("seed_alpha", 0.5))
    seed_lw_default = float(style.get("seed_lw", 1.0))
    band_alpha_default = float(style.get("band_alpha", 0.12))

    plt.figure()

    for g in groups:
        label = str(g.get("label", "group"))
        values_by_run = g.get("values_by_run", [])
        if not values_by_run:
            continue

        show_seeds = bool(g.get("show_seeds", False))
        show_band = bool(g.get("show_band", False))

        g_style = g.get("style", {}) or {}
        seed_color = g_style.get("seed_color", seed_color_default)
        seed_alpha = float(g_style.get("seed_alpha", seed_alpha_default))
        seed_lw = float(g_style.get("seed_lw", seed_lw_default))
        line_color = g_style.get("color", None)
        line_lw = float(g_style.get("lw", style.get("lw", 2.8)))
        line_ls = g_style.get("ls", style.get("ls", "-"))
        line_alpha = float(g_style.get("alpha", 1.0))
        line_z = int(g_style.get("zorder", 3))
        band_alpha = float(g_style.get("band_alpha", band_alpha_default))

        # Per-seed thin lines (optional)
        if show_seeds:
            for vs in values_by_run:
                xs, ys = _ecdf_xy(np.asarray(vs, dtype=np.float32))
                if xs.size:
                    plt.plot(xs, ys, linewidth=seed_lw, alpha=seed_alpha, color=seed_color, zorder=1)

        # Seed-aggregated curves on the common grid
        F = np.stack([
            _ecdf_on_grid(np.asarray(vs, dtype=np.float32), x_grid)
            for vs in values_by_run
        ], axis=0)
        med = np.median(F, axis=0)
        line, = plt.plot(
            x_grid,
            med,
            linewidth=line_lw,
            label=label,
            color=line_color,
            linestyle=line_ls,
            alpha=line_alpha,
            zorder=line_z,
        )

        if show_band and F.shape[0] >= 2:
            q_lo = np.quantile(F, seed_band[0], axis=0)
            q_hi = np.quantile(F, seed_band[1], axis=0)
            plt.fill_between(x_grid, q_lo, q_hi, alpha=band_alpha, color=line.get_color(), zorder=2)

    plt.xlabel(xlabel)
    plt.ylabel("ECDF")
    if title:
        plt.title(title)
    if subtitle:
        ax = plt.gca()
        ax.text(
            0.99,
            0.99,
            subtitle,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            alpha=0.85,
        )
    if xlim is not None:
        plt.xlim(float(xlim[0]), float(xlim[1]))
    # Legend (paper-friendly default can be provided via config)
    if legend is None:
        plt.legend(loc="lower right", frameon=False)
    else:
        leg = dict(legend)
        # normalize a few common keys
        if "framealpha" in leg:
            leg["framealpha"] = float(leg["framealpha"])
        if "frameon" in leg:
            leg["frameon"] = bool(leg["frameon"])
        plt.legend(**leg)
    if with_grid:
        plt.grid(True)
    plt.tight_layout()
    _save_figure_multi(
        plt.gcf(),
        out_base=out_path.with_suffix(""),
        formats=list(formats) if formats is not None else ["svg"],
        raster_dpi=dpi,
    )
    plt.close()


def _extract_gap_median(metrics: dict, *, k: int) -> float:
    """Extract similarity-gap median for a given k from retrieval_metrics.json.

    Expected schema (toy + calibration runs):
      metrics["gap_by_k"]["20"]["median"]
    """
    m = _unwrap_metrics(metrics)
    gbk = m.get("gap_by_k", None)
    if not isinstance(gbk, dict):
        return float("nan")
    rec = gbk.get(str(int(k)), None)
    if not isinstance(rec, dict):
        return float("nan")
    v = rec.get("median", float("nan"))
    try:
        return float(v)
    except Exception:
        return float("nan")


def _plot_gap_panel(
    *,
    groups: List[Dict[str, Any]],
    k: int,
    out_path: Path,
    dpi: int = 200,
    with_grid: bool = True,
    formats: List[str] | None = None,
):
    """Plot similarity-gap summaries as a small companion panel.

    We use per-seed *medians* as samples and draw a boxplot per group.
    """
    labels: List[str] = []
    data: List[List[float]] = []

    for g in groups:
        lab = str(g.get("label", "group"))
        vals = [float(x) for x in g.get("gap_medians", []) if np.isfinite(float(x))]
        if not vals:
            continue
        labels.append(lab)
        data.append(vals)

    if not data:
        return

    plt.figure(figsize=(max(4.0, 0.9 * len(labels) + 2.0), 3.5))
    plt.boxplot(data, labels=labels, showfliers=False)
    plt.ylabel(f"Similarity gap Δ(q,k) at k={int(k)} (median over queries)")
    plt.title("Similarity-gap summary (per-seed medians)")
    if with_grid:
        plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    _save_figure_multi(
        plt.gcf(),
        out_base=out_path.with_suffix(""),
        formats=list(formats) if formats is not None else ["svg"],
        raster_dpi=dpi,
    )
    plt.close()


def run(cfg: Dict[str, Any]) -> None:
    exp_name = str(cfg.get("exp_name", "exp90_plot_fig1"))
    run_name = str(cfg.get("run_name", "plot_fig1"))
    add_ts = bool(cfg.get("append_timestamp", False))

    rp = RunPaths.build(str(cfg.get("output_root", "results")), exp_name, run_name, add_timestamp=add_ts)
    rp.run_dir().mkdir(parents=True, exist_ok=True)
    dump_yaml(rp.config_snapshot_path(), cfg)

    meta = {"torch_version": torch.__version__, "platform": platform.platform()}
    dump_json(rp.meta_path(), meta)

    plot_cfg = cfg.get("plot", {}) or {}
    dpi = int(plot_cfg.get("dpi", 200))
    export_cfg = plot_cfg.get("export", {}) or {}
    formats = [str(x) for x in (export_cfg.get("formats", ["svg"]) or ["svg"])]
    with_grid = bool(plot_cfg.get("with_grid", True))
    show_seeds = bool(plot_cfg.get("show_seeds", True))
    plot_mode = str(plot_cfg.get("mode", "meanstd")).lower()  # meanstd|ecdf
    ks = [int(k) for k in plot_cfg.get("ks", [10, 20])]
    metric_mode = str(plot_cfg.get("metric", "both")).lower()  # jaccard|spearman|both

    # Styling/title overrides (paper-friendly)
    style_cfg = plot_cfg.get("style", {}) or {}
    # Optional per-metric xlim
    xlim_cfg = plot_cfg.get("xlim", {}) or {}

    def _fmt(s: str, **kw: Any) -> str:
        try:
            return s.format(**kw)
        except Exception:
            return s

    # Title/subtitle:
    # - title_* supports short paper titles
    # - subtitle is shown as a small top-right note inside axes
    title_ecdf_overlay = plot_cfg.get("title_ecdf_overlay", None)
    title_ecdf = plot_cfg.get("title_ecdf", None)
    subtitle_tpl = plot_cfg.get("subtitle", None)

    # Inputs:
    # - Classic mode: input_run_dirs (single condition)
    # - Overlay mode (ECDF only): plot.groups = [{label, input_run_dirs, ...}, ...]
    groups_cfg = plot_cfg.get("groups", None)
    if groups_cfg is not None and plot_mode != "ecdf":
        raise ValueError("plot.groups is only supported when plot.mode=ecdf")

    if groups_cfg is None:
        input_run_dirs = _resolve_input_run_dirs(cfg)
    else:
        input_run_dirs = []
    
    # load all runs
    xs_abs_by_run: List[List[int]] = []
    xs_rel_plateau_by_run: List[List[int]] = []
    xs_rel_window_by_run: List[List[int]] = []
    jac_by_run = {k: [] for k in ks}
    spr_by_run = {k: [] for k in ks}

    # Keep labels for bookkeeping
    inputs_info = []

    for rd in input_run_dirs:
        run_dir = Path(rd)
        metrics_path = run_dir / "retrieval_metrics.json"
        ckpt_list_path = run_dir / "ckpt_list.json"
        if not metrics_path.exists():
            raise FileNotFoundError(metrics_path)
        if not ckpt_list_path.exists():
            raise FileNotFoundError(ckpt_list_path)

        metrics_raw = _load_json(metrics_path)
        metrics = _unwrap_metrics(metrics_raw)
        ckpt_list = _load_json(ckpt_list_path)
        steps_by = _steps_by_ckpt_name(ckpt_list)
        idx_by = _idx_by_ckpt_name(ckpt_list)

        plateau_step = _load_plateau_step_from_ckpt_list(ckpt_list)
        # Fallback: use median selected step if plateau is missing
        sel_steps_sorted = sorted(int(r["step"]) for r in ckpt_list.get("selected", []))
        if not sel_steps_sorted:
            raise ValueError(f"selected ckpts empty: {ckpt_list_path}")
        if plateau_step is None:
            plateau_step = int(sel_steps_sorted[len(sel_steps_sorted) // 2])
        plateau_idx = _nearest_selected_index(sel_steps_sorted, int(plateau_step))

        # Reference indices for x-axis:
        # - plateau_idx: nearest selected ckpt to plateau_step
        # - window_center_idx: center of the selected ckpt window (avoids early-stop interpretation)
        window_center_idx = int(len(sel_steps_sorted) // 2)

        xs_abs, xs_rel_plateau, jac, spr = _extract_series(metrics, steps_by, idx_by, plateau_idx, ks)
        _, xs_rel_window, _, _ = _extract_series(metrics, steps_by, idx_by, window_center_idx, ks)
        xs_abs_by_run.append(xs_abs)
        xs_rel_plateau_by_run.append(xs_rel_plateau)
        xs_rel_window_by_run.append(xs_rel_window)

        for k in ks:
            jac_by_run[k].append(jac[k])
            spr_by_run[k].append(spr[k])

        inputs_info.append({
            "run_dir": str(run_dir),
            "pretrain_id": metrics.get("pretrain_id", None),
            "indices_hash": metrics.get("indices_hash", None),
            "plateau_step": int(plateau_step) if plateau_step is not None else None,
            "plateau_idx": int(plateau_idx),
        })

    # Overlay groups (ECDF only): load each group independently.
    groups_loaded: List[Dict[str, Any]] = []
    if groups_cfg is not None:
        if not isinstance(groups_cfg, list) or not groups_cfg:
            raise ValueError("plot.groups must be a non-empty list")

        for g in groups_cfg:
            if not isinstance(g, dict):
                raise ValueError("each item in plot.groups must be a dict")
            label = str(g.get("label", "group"))

            # Resolve paths using the same logic as top-level.
            g_cfg = {k: v for k, v in g.items() if k in ("input_run_dirs", "input_root", "input_runs", "input_run_dir")}
            run_dirs = _resolve_input_run_dirs(g_cfg)

            g_jac_by_run = {k: [] for k in ks}
            g_spr_by_run = {k: [] for k in ks}
            g_inputs = []

            for rd in run_dirs:
                run_dir = Path(rd)
                metrics_path = run_dir / "retrieval_metrics.json"
                ckpt_list_path = run_dir / "ckpt_list.json"
                if not metrics_path.exists():
                    raise FileNotFoundError(metrics_path)
                if not ckpt_list_path.exists():
                    raise FileNotFoundError(ckpt_list_path)

                metrics_raw = _load_json(metrics_path)
                metrics = _unwrap_metrics(metrics_raw)
                ckpt_list = _load_json(ckpt_list_path)
                steps_by = _steps_by_ckpt_name(ckpt_list)
                idx_by = _idx_by_ckpt_name(ckpt_list)

                sel_steps_sorted = sorted(int(r["step"]) for r in ckpt_list.get("selected", []))
                if not sel_steps_sorted:
                    raise ValueError(f"selected ckpts empty: {ckpt_list_path}")
                window_center_idx = int(len(sel_steps_sorted) // 2)

                _, _, jac, spr = _extract_series(metrics, steps_by, idx_by, window_center_idx, ks)
                for k in ks:
                    g_jac_by_run[k].append(jac[k])
                    g_spr_by_run[k].append(spr[k])

                g_inputs.append({
                    "run_dir": str(run_dir),
                    "pair_mode": metrics.get("pair_mode", None),
                    "pretrain_id": metrics.get("pretrain_id", None),
                    "indices_hash": metrics.get("indices_hash", None),
                })

            groups_loaded.append({
                "label": label,
                "values_by_run_jaccard": g_jac_by_run,
                "values_by_run_spearman": g_spr_by_run,
                "show_seeds": bool(g.get("show_seeds", False)),
                "show_band": bool(g.get("show_band", False)),
                "inputs": g_inputs,
            })

    out_dir = rp.run_dir() / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # titles: take first metrics as representative
    if groups_cfg is None:
        rep_metrics = _unwrap_metrics(_load_json(Path(input_run_dirs[0]) / "retrieval_metrics.json"))
        layer = str(rep_metrics.get("layer", "unknown_layer"))
        split = str(rep_metrics.get("split", "unknown_split"))
        pair_mode = str(rep_metrics.get("pair_mode", "unknown_mode"))
    else:
        g0 = groups_loaded[0]
        rep_metrics = _unwrap_metrics(_load_json(Path(g0["inputs"][0]["run_dir"]) / "retrieval_metrics.json"))
        layer = str(rep_metrics.get("layer", "unknown_layer"))
        split = str(rep_metrics.get("split", "unknown_split"))
        pair_mode = "overlay"

    # Choose x-axis.
    # Default is window-relative index to avoid any interpretation tied to early stopping / plateau criteria.
    x_axis = str(plot_cfg.get("x_axis", "window_rel_index")).lower()
    if x_axis not in ("step", "window_rel_index", "plateau_rel_index"):
        raise ValueError(f"unknown plot.x_axis: {x_axis}")

    if x_axis == "step":
        x_label = "Checkpoint step (b-step of pair a→b)"
    elif x_axis == "plateau_rel_index":
        x_label = "Δckpt index from plateau (0 = nearest plateau ckpt)"
    else:
        x_label = "Δckpt index in selected window (0 = window center ckpt)"

    # plot per k
    saved = []

    if metric_mode in ("jaccard", "both"):
        for k in ks:
            out_path = out_dir / f"fig1_jaccard_k{k}"
            if plot_mode == "ecdf":
                if groups_cfg is None:
                    main_title = (
                        _fmt(str(title_ecdf), metric="jaccard", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(title_ecdf, str) and title_ecdf.strip()
                        else f"Retrieval instability distribution (ECDF) | layer={layer} split={split} mode={pair_mode}"
                    )
                    subtitle = (
                        _fmt(str(subtitle_tpl), metric="jaccard", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(subtitle_tpl, str) and subtitle_tpl.strip()
                        else None
                    )
                    _plot_ecdf_seed_band(
                        values_by_run=jac_by_run[k],
                        xlabel=f"Mean Jaccard overlap (top-{k})",
                        title=main_title,
                        out_path=out_path,
                        show_seeds=show_seeds,
                        dpi=dpi,
                        with_grid=with_grid,
                        style=style_cfg,
                        subtitle=subtitle,
                        xlim=tuple(xlim_cfg.get("jaccard")) if isinstance(xlim_cfg.get("jaccard"), (list, tuple)) and len(xlim_cfg.get("jaccard")) == 2 else None,
                        formats=formats,
                    )
                else:
                    overlay = []
                    for g in groups_loaded:
                        overlay.append({
                            "label": g["label"],
                            "values_by_run": g["values_by_run_jaccard"][k],
                            "show_seeds": g["show_seeds"],
                            "show_band": g["show_band"],
                            "style": (plot_cfg.get("group_styles", {}) or {}).get(str(g["label"]), {}),
                        })
                    main_title = (
                        _fmt(str(title_ecdf_overlay), metric="jaccard", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(title_ecdf_overlay, str) and title_ecdf_overlay.strip()
                        else f"Retrieval instability (ECDF overlay) | layer={layer} split={split}"
                    )
                    subtitle = (
                        _fmt(str(subtitle_tpl), metric="jaccard", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(subtitle_tpl, str) and subtitle_tpl.strip()
                        else None
                    )
                    _plot_ecdf_overlay_groups(
                        groups=overlay,
                        xlabel=f"Mean Jaccard overlap (top-{k})",
                        title=main_title,
                        out_path=out_path,
                        dpi=dpi,
                        with_grid=with_grid,
                        style=style_cfg,
                        subtitle=subtitle,
                        xlim=tuple(xlim_cfg.get("jaccard")) if isinstance(xlim_cfg.get("jaccard"), (list, tuple)) and len(xlim_cfg.get("jaccard")) == 2 else None,
                        legend=(plot_cfg.get("legend", None) or None),
                        formats=formats,
                    )
            else:
                if x_axis == "step":
                    xs = xs_abs_by_run
                elif x_axis == "plateau_rel_index":
                    xs = xs_rel_plateau_by_run
                else:
                    xs = xs_rel_window_by_run
                x, ys_aligned, _ = _align_by_x(xs, jac_by_run[k])
                _plot_mean_std_with_seeds(
                    x=x,
                    ys_by_run=ys_aligned,
                    xlabel=x_label,
                    ylabel=f"Mean Jaccard overlap (top-{k})",
                    title=f"Retrieval instability (Jaccard@{k}) | layer={layer} split={split} mode={pair_mode}",
                    out_path=out_path,
                    show_seeds=show_seeds,
                    dpi=dpi,
                    with_grid=with_grid,
                    formats=formats,
                )
            saved.append(str(out_path))

    if metric_mode in ("spearman", "both"):
        for k in ks:
            out_path = out_dir / f"fig1_spearman_k{k}"
            if plot_mode == "ecdf":
                if groups_cfg is None:
                    main_title = (
                        _fmt(str(title_ecdf), metric="spearman", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(title_ecdf, str) and title_ecdf.strip()
                        else f"Retrieval instability distribution (ECDF) | layer={layer} split={split} mode={pair_mode}"
                    )
                    subtitle = (
                        _fmt(str(subtitle_tpl), metric="spearman", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(subtitle_tpl, str) and subtitle_tpl.strip()
                        else None
                    )
                    _plot_ecdf_seed_band(
                        values_by_run=spr_by_run[k],
                        xlabel=f"Mean Spearman rank corr. (on intersected top-{k})",
                        title=main_title,
                        out_path=out_path,
                        show_seeds=show_seeds,
                        dpi=dpi,
                        with_grid=with_grid,
                        style=style_cfg,
                        subtitle=subtitle,
                        xlim=tuple(xlim_cfg.get("spearman")) if isinstance(xlim_cfg.get("spearman"), (list, tuple)) and len(xlim_cfg.get("spearman")) == 2 else None,
                        formats=formats,
                    )
                else:
                    overlay = []
                    for g in groups_loaded:
                        overlay.append({
                            "label": g["label"],
                            "values_by_run": g["values_by_run_spearman"][k],
                            "show_seeds": g["show_seeds"],
                            "show_band": g["show_band"],
                            "style": (plot_cfg.get("group_styles", {}) or {}).get(str(g["label"]), {}),
                        })
                    main_title = (
                        _fmt(str(title_ecdf_overlay), metric="spearman", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(title_ecdf_overlay, str) and title_ecdf_overlay.strip()
                        else f"Retrieval instability (ECDF overlay) | layer={layer} split={split}"
                    )
                    subtitle = (
                        _fmt(str(subtitle_tpl), metric="spearman", k=k, layer=layer, split=split, mode=pair_mode)
                        if isinstance(subtitle_tpl, str) and subtitle_tpl.strip()
                        else None
                    )
                    _plot_ecdf_overlay_groups(
                        groups=overlay,
                        xlabel=f"Mean Spearman rank corr. (on intersected top-{k})",
                        title=main_title,
                        out_path=out_path,
                        dpi=dpi,
                        with_grid=with_grid,
                        style=style_cfg,
                        subtitle=subtitle,
                        xlim=tuple(xlim_cfg.get("spearman")) if isinstance(xlim_cfg.get("spearman"), (list, tuple)) and len(xlim_cfg.get("spearman")) == 2 else None,
                        legend=(plot_cfg.get("legend", None) or None),
                        formats=formats,
                    )
            else:
                if x_axis == "step":
                    xs = xs_abs_by_run
                elif x_axis == "plateau_rel_index":
                    xs = xs_rel_plateau_by_run
                else:
                    xs = xs_rel_window_by_run
                x, ys_aligned, _ = _align_by_x(xs, spr_by_run[k])
                _plot_mean_std_with_seeds(
                    x=x,
                    ys_by_run=ys_aligned,
                    xlabel=x_label,
                    ylabel=f"Mean Spearman rank corr. (on intersected top-{k})",
                    title=f"Retrieval instability (Spearman@{k}) | layer={layer} split={split} mode={pair_mode}",
                    out_path=out_path,
                    show_seeds=show_seeds,
                    dpi=dpi,
                    with_grid=with_grid,
                    formats=formats,
                )
            saved.append(str(out_path))

    # Optional: similarity-gap companion panel
    gap_cfg = plot_cfg.get("gap", {}) or {}
    gap_enabled = bool(gap_cfg.get("enabled", False))
    if gap_enabled:
        gap_k = int(gap_cfg.get("k", max(ks)))
        gap_groups: List[Dict[str, Any]] = []
        if groups_cfg is None:
            # Single condition: treat input_run_dirs as seeds
            meds = []
            for rd in input_run_dirs:
                metrics_path = Path(rd) / "retrieval_metrics.json"
                if not metrics_path.exists():
                    continue
                meds.append(_extract_gap_median(_load_json(metrics_path), k=gap_k))
            gap_groups.append({"label": "run", "gap_medians": meds})
        else:
            for g in groups_cfg:
                label = str(g.get("label", "group"))
                run_dirs = _resolve_input_run_dirs(g)
                meds = []
                for rd in run_dirs:
                    metrics_path = Path(rd) / "retrieval_metrics.json"
                    if not metrics_path.exists():
                        continue
                    meds.append(_extract_gap_median(_load_json(metrics_path), k=gap_k))
                gap_groups.append({"label": label, "gap_medians": meds})

        gap_out = out_dir / f"fig1_gap_k{gap_k}"
        _plot_gap_panel(groups=gap_groups, k=gap_k, out_path=gap_out, dpi=dpi, with_grid=with_grid, formats=formats)
        if gap_out.exists():
            saved.append(str(gap_out))

    if groups_cfg is None:
        summary_inputs = inputs_info
    else:
        summary_inputs = [{"label": g["label"], "inputs": g["inputs"]} for g in groups_loaded]

    dump_json(
        rp.summary_path(),
        {"inputs": summary_inputs, "saved": saved, "x_axis": x_axis, "x_label": x_label, "overlay": groups_cfg is not None},
    )

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()}")
    for p in saved:
        print(" -", p)


if __name__ == "__main__":
    raise RuntimeError("Do not run this file directly. Use scripts/run.py")
