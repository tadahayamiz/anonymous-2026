# experiments/exp91_plot_fig2/main.py
from __future__ import annotations

import csv
import platform
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Iterable

import numpy as np
import torch
import matplotlib.pyplot as plt

from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.utils import set_seed


def _save_figure_multi(
    fig: Any,
    *,
    out_base: Path,
    formats: list[str],
    raster_dpi: int,
) -> list[Path]:
    """Save a figure in one or more formats.

    Args:
        fig: matplotlib figure
        out_base: output path without extension
        formats: e.g., ["svg"] or ["svg", "png"]
        raster_dpi: dpi used for raster formats only
    Returns:
        List of written paths.
    """

    outs: list[Path] = []
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fmt = str(fmt).strip().lower()
        if not fmt:
            continue
        out_path = out_base.with_suffix("." + fmt)
        save_kw: dict[str, Any] = {"bbox_inches": "tight"}
        if fmt in {"png", "jpg", "jpeg", "tif", "tiff"}:
            save_kw["dpi"] = int(raster_dpi)
        fig.savefig(str(out_path), **save_kw)
        outs.append(out_path)
    return outs


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = []
        for row in r:
            d = dict(row)
            # Backward compat: exp31 tables may use 'layer' instead of 'stage'
            if "stage" not in d and "layer" in d:
                d["stage"] = d["layer"]
            rows.append(d)
        return rows




def _resolve_csv_path(p: str | Path, analysis_dir: Path) -> Path:
    """Resolve CSV paths recorded in exp31 manifests.

    New format (fixed): relative paths like 'tables/ed_pr....csv'.
    Old buggy format: absolute paths pointing to '...ana_xxx.tmp-.../tables/...csv'.

    This resolver supports both.
    """
    p = Path(p)
    if p.is_absolute():
        if p.exists():
            return p
        # Backward compat: manifest may point to tmp dir that was renamed away.
        return analysis_dir / 'tables' / p.name
    return analysis_dir / p


def _as_bool(x: Any, default: bool = False) -> bool:
    if x is None:
        return default
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
    return default


def _get_style(plot_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return plot style dict (override-friendly).

    This mirrors the Fig1/exp90 philosophy: keep plotting knobs in config so
    users can tune aesthetics via overrides without code changes.
    """
    style = plot_cfg.get("style", {}) or {}
    if not isinstance(style, dict):
        raise TypeError("plot.style must be a dict")
    return style


def _x_from_steps(steps: np.ndarray, x_axis: str) -> tuple[np.ndarray, str]:
    """Convert raw step values to x coordinates based on x_axis mode."""
    if x_axis == "step":
        return steps.astype(float), "step"
    if x_axis == "pair_index":
        return np.arange(int(steps.shape[0]), dtype=float), "late-phase checkpoint pair index"
    raise ValueError(f"unknown plot.x_axis: {x_axis}")


def _make_title(default_title: str, plot_cfg: dict[str, Any]) -> str:
    """Build a plot title with optional user overrides.

    If plot.title is provided, it replaces the default title.
    If plot.subtitle is provided, it is appended on a new line.
    """
    t = plot_cfg.get("title", None)
    if isinstance(t, str) and t.strip():
        title = t.strip()
    else:
        title = default_title

    sub = plot_cfg.get("subtitle", None)
    if isinstance(sub, str) and sub.strip():
        title = f"{title}\n{sub.strip()}"
    return title


def _override_label(default_label: str, plot_cfg: dict[str, Any], key: str) -> str:
    v = plot_cfg.get(key, None)
    if isinstance(v, str) and v.strip():
        return v.strip()
    return default_label

def plot_lines(
    x: np.ndarray,
    series: Dict[str, np.ndarray],
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    emphasize: list[str] | None = None,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    series_std: Optional[Dict[str, np.ndarray]] = None,
    band_alpha: float = 0.12,
    annotation: Optional[str] = None,
    style: Optional[dict[str, Any]] = None,
    formats: list[str] | None = None,
) -> None:
    emphasize = set(emphasize or [])
    style = style or {}
    dpi = int(style.get("dpi", 200))
    grid = _as_bool(style.get("grid", False), default=False)
    legend = _as_bool(style.get("legend", True), default=True)
    band_alpha = float(style.get("band_alpha", band_alpha))
    # Optional per-stage colors.
    colors = style.get("colors", {}) or {}
    if colors is not None and not isinstance(colors, dict):
        raise TypeError("plot.style.colors must be a dict")

    plt.figure()
    line_colors: Dict[str, Any] = {}
    for name, y in series.items():
        lw = 2.5 if name in emphasize else 1.0
        color = colors.get(name, None) if isinstance(colors, dict) else None
        (ln,) = plt.plot(x, y, label=name, linewidth=lw, color=color)
        line_colors[name] = ln.get_color()

        # Optional per-series uncertainty (mean±std across runs/seeds)
        if series_std is not None and name in series_std:
            s = series_std[name]
            if s.shape != y.shape:
                raise ValueError(f"series_std[{name}] shape mismatch: {s.shape} vs {y.shape}")
            plt.fill_between(
                x,
                y - s,
                y + s,
                color=ln.get_color(),
                alpha=band_alpha,
                linewidth=0,
            )

    # Optional calibration bands: horizontal mean±std for each stage.
    if bands:
        xmin = float(np.min(x))
        xmax = float(np.max(x))
        xx = np.array([xmin, xmax], dtype=float)
        for name, (m, s) in bands.items():
            if name not in line_colors:
                continue
            yy_lo = np.array([m - s, m - s], dtype=float)
            yy_hi = np.array([m + s, m + s], dtype=float)
            plt.fill_between(xx, yy_lo, yy_hi, color=line_colors[name], alpha=band_alpha, linewidth=0)
            if _as_bool(style.get("calib_show_mean_line", False), default=False):
                plt.plot(xx, np.array([m, m], dtype=float), color=line_colors[name], alpha=0.8, linewidth=2.0)
    if grid:
        plt.grid(True)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    if legend:
        plt.legend()
    if annotation:
        plt.gca().text(
            0.99,
            0.02,
            annotation,
            ha="right",
            va="bottom",
            transform=plt.gca().transAxes,
            fontsize=9,
        )
    plt.tight_layout()
    _save_figure_multi(
        plt.gcf(),
        out_base=out_path.with_suffix(""),
        formats=list(formats) if formats is not None else ["svg"],
        raster_dpi=dpi,
    )
    plt.close()


def plot_overlay_lines(
    x_list: list[np.ndarray],
    series_list: list[dict[str, np.ndarray]],
    labels: list[str],
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    emphasize: list[str] | None = None,
    style: Optional[dict[str, Any]] = None,
    calib_bands: Optional[Dict[str, Tuple[float, float]]] = None,
    calib_mode: str = "line",
    legend_policy: str = "full",
    formats: list[str] | None = None,
) -> None:
    """Overlay per-analysis lines without aggregation.

    This is designed for Fig2b: seeds may have different step grids.
    We avoid the 'common-step intersection' requirement in aggregate mode.
    """
    style = style or {}
    emphasize = set(emphasize or [])

    dpi = int(style.get("dpi", 200))
    grid = _as_bool(style.get("grid", False), default=False)
    legend = _as_bool(style.get("legend", True), default=True)
    legend_policy = str(legend_policy or "full").strip().lower()
    if legend_policy not in {"full", "none", "calib_only", "stages_only"}:
        raise ValueError(
            "legend_policy must be one of full|none|calib_only|stages_only, got: "
            + legend_policy
        )
    if legend_policy == "none":
        legend = False
    seed_alpha = float(style.get("seed_line_alpha", 0.7))
    seed_lw = float(style.get("seed_line_width", 1.25))

    # Optional per-stage colors (e.g., {"stage4": "#1f77b4"}).
    colors = style.get("colors", {}) or {}
    if colors is not None and not isinstance(colors, dict):
        raise TypeError("plot.style.colors must be a dict")

    # Optional linestyle cycle for seeds.
    linestyles = style.get("seed_linestyles", ["-", "--", ":", "-."]) or ["-"]
    if not isinstance(linestyles, (list, tuple)):
        raise TypeError("plot.style.seed_linestyles must be a list")

    plt.figure()

    # Collect all stages to keep legend stable.
    stages_all = sorted({st for s in series_list for st in s.keys()})

    # Plot: one line per (label, stage).
    for i, (x, series, lab) in enumerate(zip(x_list, series_list, labels)):
        ls = linestyles[i % len(linestyles)]
        for st in stages_all:
            if st not in series:
                continue
            lw = float(style.get("mean_line_width", 2.5)) if st in emphasize else seed_lw
            color = colors.get(st, None) if isinstance(colors, dict) else None
            if legend_policy == "full":
                label = f"{lab}:{st}"
            else:
                # Do not include seed-specific entries in legend.
                label = None
            plt.plot(
                x,
                series[st],
                label=label,
                linewidth=lw,
                alpha=seed_alpha,
                linestyle=ls,
                color=color,
            )

    # Optional calibration overlay (recommended as a thin 'floor' line).
    if calib_bands and calib_mode in {"line", "both", "band"}:
        xmin = float(min(np.min(x) for x in x_list))
        xmax = float(max(np.max(x) for x in x_list))
        xx = np.array([xmin, xmax], dtype=float)
        calib_alpha = float(style.get("calib_alpha", 0.8))
        calib_lw = float(style.get("calib_line_width", 2.0))
        band_alpha = float(style.get("band_alpha", 0.12))
        calib_color = None
        if isinstance(colors, dict):
            calib_color = colors.get("calib", None)
        first_calib_labeled = False
        for st, (m, s) in calib_bands.items():
            if st not in stages_all:
                continue
            color = colors.get(st, calib_color) if isinstance(colors, dict) else calib_color
            if calib_mode in {"line", "both"}:
                label = None
                if legend_policy == "calib_only" and not first_calib_labeled:
                    label = "calib (fp16↔fp32)"
                    first_calib_labeled = True
                plt.plot(
                    xx,
                    np.array([m, m], dtype=float),
                    linewidth=calib_lw,
                    alpha=calib_alpha,
                    color=color,
                    label=label,
                )
            if calib_mode in {"band", "both"}:
                yy_lo = np.array([m - s, m - s], dtype=float)
                yy_hi = np.array([m + s, m + s], dtype=float)
                plt.fill_between(xx, yy_lo, yy_hi, alpha=band_alpha, linewidth=0, color=color)

    # Legend without seed entries (stages only): create dummy handles.
    if legend and legend_policy == "stages_only":
        for st in stages_all:
            color = colors.get(st, None) if isinstance(colors, dict) else None
            plt.plot([], [], label=st, color=color, linewidth=2.0, alpha=1.0)

    if grid:
        plt.grid(True)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    if legend:
        plt.legend()

    plt.tight_layout()
    _save_figure_multi(
        plt.gcf(),
        out_base=out_path.with_suffix(""),
        formats=list(formats) if formats is not None else ["svg"],
        raster_dpi=dpi,
    )
    plt.close()


def run(cfg: Dict[str, Any]) -> None:
    exp_name = str(cfg.get("exp_name", "exp91_plot_fig2"))
    run_name = str(cfg.get("run_name", "fig2"))
    add_ts = bool(cfg.get("append_timestamp", True))

    rp = RunPaths.build(str(cfg.get("output_root", "results")), exp_name, run_name, add_timestamp=add_ts)
    rp.run_dir().mkdir(parents=True, exist_ok=True)
    dump_yaml(rp.config_snapshot_path(), cfg)

    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    meta = {"torch_version": torch.__version__, "platform": platform.platform(), "seed": seed}
    dump_json(rp.meta_path(), meta)

    store = maybe_store_from_cfg(cfg)

    plot_cfg = cfg.get("plot", {}) or {}

    export_cfg = plot_cfg.get("export", {}) or {}
    formats = [str(x) for x in (export_cfg.get("formats", ["svg"]) or ["svg"])]

    analysis_id = plot_cfg.get("analysis_id", None)
    analysis_ids = plot_cfg.get("analysis_ids", None)
    analysis_ids_file = plot_cfg.get("analysis_ids_file", None)
    if analysis_ids_file is not None:
        # Prefer file if provided (mirrors exp90 convenience).
        import json

        p = Path(str(analysis_ids_file))
        if not p.exists():
            raise FileNotFoundError(f"plot.analysis_ids_file not found: {p}")
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, list) or len(obj) == 0:
            raise ValueError("plot.analysis_ids_file must contain a non-empty JSON list")
        analysis_ids = [str(x) for x in obj]
    if analysis_ids is not None and not isinstance(analysis_ids, (list, tuple)):
        raise TypeError("plot.analysis_ids must be a list of analysis IDs")

    # Backward compatible: allow single analysis_id.
    if analysis_ids is None:
        if not analysis_id:
            raise ValueError("plot.analysis_id must be set (or provide plot.analysis_ids)")
        analysis_ids = [analysis_id]
    else:
        if len(analysis_ids) == 0:
            raise ValueError("plot.analysis_ids must be non-empty")
        # Keep analysis_id for summary/backward compat.
        analysis_id = analysis_ids[0]

    calib_analysis_id = plot_cfg.get("calib_analysis_id", None)
    calib_bands_cka: Optional[Dict[str, Tuple[float, float]]] = None
    calib_ed_relerr: Optional[Dict[str, Tuple[float, float]]] = None

    emphasize = [str(x) for x in plot_cfg.get("emphasize", ["stage3", "stage4"]) ]
    stages_filter = plot_cfg.get("stages", None)
    if stages_filter is not None:
        if not isinstance(stages_filter, (list, tuple)):
            raise TypeError("plot.stages must be a list of stage names")
        stages_filter = [str(s) for s in stages_filter]

    import json

    def _load_manifest(aid: str) -> tuple[Path, dict[str, Any]]:
        ad = store.analysis_dir(str(aid))
        mp = ad / "manifest.json"
        if not mp.exists():
            raise FileNotFoundError(f"analysis manifest not found: {mp}")
        return ad, json.loads(mp.read_text(encoding="utf-8"))

    manifests: list[tuple[str, Path, dict[str, Any]]] = []
    for aid in analysis_ids:
        ad, mf = _load_manifest(str(aid))
        manifests.append((str(aid), ad, mf))

    # Optional: load calibration summary (fp16 vs fp32) produced by exp34.
    if calib_analysis_id:
        calib_dir = store.analysis_dir(str(calib_analysis_id))
        calib_manifest_path = calib_dir / "manifest.json"
        if not calib_manifest_path.exists():
            raise FileNotFoundError(f"calibration manifest not found: {calib_manifest_path}")
        calib_manifest = json.loads(calib_manifest_path.read_text(encoding="utf-8"))
        calib_summary_path = Path(str(calib_manifest.get("calib_summary_path", "")))
        if not calib_summary_path.exists():
            # Backward compat: allow placing summary under calib_dir
            fallback = calib_dir / "calib_summary.json"
            if fallback.exists():
                calib_summary_path = fallback
            else:
                raise FileNotFoundError(
                    "calibration summary json not found. expected calib_summary_path in calib manifest or "
                    f"{fallback}"
                )
        calib_summary = json.loads(calib_summary_path.read_text(encoding="utf-8"))
        calib_bands_cka = {
            str(k): (float(v["cka_mean"]), float(v["cka_std"]))
            for k, v in (calib_summary.get("stages", {}) or {}).items()
            if "cka_mean" in v and "cka_std" in v
        }
        calib_ed_relerr = {
            str(k): (float(v["ed_relerr_mean"]), float(v["ed_relerr_std"]))
            for k, v in (calib_summary.get("stages", {}) or {}).items()
            if "ed_relerr_mean" in v and "ed_relerr_std" in v
        }

    out_dir = rp.run_dir()
    (out_dir / "figs").mkdir(parents=True, exist_ok=True)

    def _group_runs(mf: dict[str, Any]) -> list[dict[str, Any]]:
        runs = mf.get("runs", [])
        if not isinstance(runs, list):
            raise TypeError("manifest.runs must be a list")
        return runs

    def _extract_stage_series(rows: list[dict[str, Any]], value_key: str, step_key: str) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
        """Return (steps_sorted, {stage: y_by_step}, split). Assumes rows are already filtered to one run."""
        if not rows:
            raise ValueError("empty rows")
        split = str(rows[0].get("split", ""))
        steps = np.array(sorted({int(r[step_key]) for r in rows}), dtype=int)
        stages = sorted({str(r["stage"]) for r in rows})
        if stages_filter is not None:
            stages = [s for s in stages if s in set(stages_filter)]
        by_stage: dict[str, np.ndarray] = {}
        for st in stages:
            by_stage[st] = np.array([float(r[value_key]) for r in rows if str(r["stage"]) == st], dtype=float)
        return steps, by_stage, split

    # Plot modes:
    #  - single: one analysis_id -> plot per run (backward compatible)
    #  - aggregate: multiple analysis_ids -> aggregate across analyses for each stage (mean±std on common steps)
    #  - overlay_lines: multiple analysis_ids -> overlay per-analysis lines WITHOUT aggregation
    plot_mode = str(plot_cfg.get("mode", "")).strip().lower() if plot_cfg.get("mode", None) is not None else ""
    if not plot_mode:
        plot_mode = "aggregate" if len(manifests) > 1 else "single"
    if plot_mode not in {"single", "aggregate", "overlay_lines"}:
        raise ValueError(f"plot.mode must be one of single|aggregate|overlay_lines, got: {plot_mode}")

    x_axis = str(plot_cfg.get("x_axis", "step")).strip().lower()
    # If true, show (t→t+1) on the x label for consecutive pairs.
    # Default is false to keep labels short for paper figures.
    show_pair_transition = _as_bool(plot_cfg.get("show_pair_transition", False), default=False)
    style = _get_style(plot_cfg)
    out_prefix = str(plot_cfg.get("out_prefix", "fig2")).strip() or "fig2"
    outputs = plot_cfg.get("outputs", None)
    if outputs is None:
        outputs = ["ed", "cka"]
    if not isinstance(outputs, (list, tuple)):
        raise TypeError("plot.outputs must be a list like ['cka'] or ['ed','cka']")
    outputs = [str(x).strip().lower() for x in outputs]
    for o in outputs:
        if o not in {"ed", "cka"}:
            raise ValueError(f"plot.outputs contains invalid entry: {o} (allowed: ed, cka)")

    legend_policy = str(plot_cfg.get("legend_policy", "full")).strip().lower() or "full"
    calib_mode = str(plot_cfg.get("calib_mode", "band")).strip().lower()
    if calib_mode not in {"band", "line", "both"}:
        raise ValueError(f"plot.calib_mode must be one of band|line|both, got: {calib_mode}")

    # Aggregate assumes each analysis has exactly one run entry.
    if plot_mode == "aggregate":
        ed_series_list: list[tuple[np.ndarray, dict[str, np.ndarray], str]] = []
        cka_series_list: list[tuple[np.ndarray, dict[str, np.ndarray], str]] = []

        for aid, _ad, mf in manifests:
            runs = _group_runs(mf)
            if len(runs) != 1:
                raise ValueError(
                    f"aggregate mode expects exactly 1 run per analysis_id, got {len(runs)} for {aid}"
                )
            ri = runs[0]
            ed_rows = _read_csv_rows(_resolve_csv_path(ri["ed_csv"], _ad))
            cka_rows = _read_csv_rows(_resolve_csv_path(ri["cka_csv"], _ad))
            ed_steps, ed_by_stage, ed_split = _extract_stage_series(ed_rows, value_key="ed_pr", step_key="step")
            cka_steps, cka_by_stage, cka_split = _extract_stage_series(cka_rows, value_key="cka", step_key="step_b")
            ed_series_list.append((ed_steps, ed_by_stage, ed_split))
            cka_series_list.append((cka_steps, cka_by_stage, cka_split))

        def _intersect_steps(step_arrays: Iterable[np.ndarray]) -> np.ndarray:
            common = None
            for a in step_arrays:
                s = set(map(int, a.tolist()))
                common = s if common is None else (common & s)
            return np.array(sorted(common or []), dtype=int)

        ed_steps_common = _intersect_steps([s for s, _, _ in ed_series_list])
        cka_steps_common = _intersect_steps([s for s, _, _ in cka_series_list])
        if ed_steps_common.size == 0 or cka_steps_common.size == 0:
            raise ValueError("no common steps across analyses; cannot aggregate")

        def _align(steps_src: np.ndarray, y_src: np.ndarray, steps_tgt: np.ndarray) -> np.ndarray:
            idx = {int(s): i for i, s in enumerate(steps_src.tolist())}
            return np.array([y_src[idx[int(s)]] for s in steps_tgt.tolist()], dtype=float)

        stages_all = sorted({st for _, d, _ in ed_series_list for st in d.keys()})
        if stages_filter is not None:
            stages_all = [s for s in stages_all if s in set(stages_filter)]

        ed_mean: dict[str, np.ndarray] = {}
        ed_std: dict[str, np.ndarray] = {}
        for st in stages_all:
            mats = []
            for steps_i, d_i, _ in ed_series_list:
                if st not in d_i:
                    continue
                mats.append(_align(steps_i, d_i[st], ed_steps_common))
            mat = np.stack(mats, axis=0)
            ed_mean[st] = mat.mean(axis=0)
            ed_std[st] = mat.std(axis=0, ddof=0)

        cka_mean: dict[str, np.ndarray] = {}
        cka_std: dict[str, np.ndarray] = {}
        for st in sorted({st for _, d, _ in cka_series_list for st in d.keys()}):
            if stages_filter is not None and st not in set(stages_filter):
                continue
            mats = []
            for steps_i, d_i, _ in cka_series_list:
                if st not in d_i:
                    continue
                mats.append(_align(steps_i, d_i[st], cka_steps_common))
            mat = np.stack(mats, axis=0)
            cka_mean[st] = mat.mean(axis=0)
            cka_std[st] = mat.std(axis=0, ddof=0)

        split = ed_series_list[0][2] if ed_series_list else ""
        title_suffix = f"aggregate(n={len(manifests)})"

        if "ed" in outputs:
            x_ed, xlabel_ed = _x_from_steps(ed_steps_common, x_axis)
            xlabel_ed = _override_label(xlabel_ed, plot_cfg, "x_label")
            plot_lines(
                x=x_ed,
                series=ed_mean,
                series_std=ed_std,
                title=_make_title(f"Effective dimension (PR) | {title_suffix} | split={split}", plot_cfg),
                xlabel=xlabel_ed,
                ylabel=_override_label("effective dimension (PR)", plot_cfg, "y_label"),
                out_path=out_dir / "figs" / f"{out_prefix}_ed_pr.{title_suffix}.{split}",
                emphasize=emphasize,
                style=style,
                formats=formats,
                annotation=(
                    None
                    if not calib_ed_relerr
                    else "calib fp16↔fp32 ED rel.err (mean±sd): "
                    + ", ".join(
                        [
                            f"{st}={m*100:.2f}±{s*100:.2f}%"
                            for st, (m, s) in sorted(calib_ed_relerr.items())
                            if stages_filter is None or st in set(stages_filter)
                        ]
                    )
                ),
            )

        if "cka" in outputs:
            x_cka, xlabel_cka = _x_from_steps(cka_steps_common, x_axis)
            if x_axis == "pair_index" and show_pair_transition:
                xlabel_cka = "late-phase checkpoint pair index (t→t+1)"
            xlabel_cka = _override_label(xlabel_cka, plot_cfg, "x_label")
            plot_lines(
                x=x_cka,
                series=cka_mean,
                series_std=cka_std,
                title=_make_title(f"Linear CKA (consecutive) | {title_suffix} | split={split}", plot_cfg),
                xlabel=xlabel_cka if x_axis != "step" else _override_label("step (ckpt_{t+1})", plot_cfg, "x_label"),
                ylabel=_override_label("linear CKA", plot_cfg, "y_label"),
                out_path=out_dir / "figs" / f"{out_prefix}_cka_consecutive.{title_suffix}.{split}",
                emphasize=emphasize,
                bands=calib_bands_cka if calib_mode in {"band", "both"} else None,
                style=style,
                formats=formats,
            )

    elif plot_mode == "overlay_lines":
        # Overlay per-analysis series without requiring common steps.
        ed_x_list: list[np.ndarray] = []
        ed_series_list: list[dict[str, np.ndarray]] = []
        cka_x_list: list[np.ndarray] = []
        cka_series_list: list[dict[str, np.ndarray]] = []
        labels: list[str] = []

        for aid, _ad, mf in manifests:
            runs = _group_runs(mf)
            if len(runs) != 1:
                raise ValueError(
                    f"overlay_lines expects exactly 1 run per analysis_id, got {len(runs)} for {aid}"
                )
            ri = runs[0]
            lab = str(ri.get("run", aid))
            labels.append(lab)

            ed_rows = _read_csv_rows(_resolve_csv_path(ri["ed_csv"], _ad))
            cka_rows = _read_csv_rows(_resolve_csv_path(ri["cka_csv"], _ad))

            ed_steps, ed_by_stage, _split = _extract_stage_series(ed_rows, value_key="ed_pr", step_key="step")
            cka_steps, cka_by_stage, _split2 = _extract_stage_series(cka_rows, value_key="cka", step_key="step_b")

            x_ed, xlabel_ed = _x_from_steps(ed_steps, x_axis)
            x_cka, xlabel_cka = _x_from_steps(cka_steps, x_axis)
            if x_axis == "pair_index" and show_pair_transition:
                xlabel_cka = "late-phase checkpoint pair index (t→t+1)"
            ed_x_list.append(x_ed)
            ed_series_list.append(ed_by_stage)
            cka_x_list.append(x_cka)
            cka_series_list.append(cka_by_stage)

        title_suffix = f"overlay(n={len(manifests)})"
        if "ed" in outputs:
            xlabel_ed = _override_label(xlabel_ed, plot_cfg, "x_label")
            plot_overlay_lines(
                x_list=ed_x_list,
                series_list=ed_series_list,
                labels=labels,
                title=_make_title(f"Effective dimension (PR) | {title_suffix}", plot_cfg),
                xlabel=xlabel_ed,
                ylabel=_override_label("effective dimension (PR)", plot_cfg, "y_label"),
                out_path=out_dir / "figs" / f"{out_prefix}_ed_pr.{title_suffix}",
                emphasize=emphasize,
                style=style,
                calib_bands=None,
                legend_policy=legend_policy,
                formats=formats,
            )

        if "cka" in outputs:
            xlabel_plot = xlabel_cka if x_axis != "step" else "step (ckpt_{t+1})"
            xlabel_plot = _override_label(xlabel_plot, plot_cfg, "x_label")
            plot_overlay_lines(
                x_list=cka_x_list,
                series_list=cka_series_list,
                labels=labels,
                title=_make_title(f"Linear CKA (consecutive) | {title_suffix}", plot_cfg),
                xlabel=xlabel_plot,
                ylabel=_override_label("linear CKA", plot_cfg, "y_label"),
                out_path=out_dir / "figs" / f"{out_prefix}_cka_consecutive.{title_suffix}",
                emphasize=emphasize,
                style=style,
                calib_bands=calib_bands_cka,
                calib_mode=calib_mode,
                legend_policy=legend_policy,
                formats=formats,
            )

    else:
        # Backward compatible: plot per run within a single analysis.
        _aid, _ana_dir, manifest = manifests[0]
        for run_info in manifest.get("runs", []):
            run_name_in = run_info["run"]
            ed_csv = _resolve_csv_path(run_info["ed_csv"], _ana_dir)
            cka_csv = _resolve_csv_path(run_info["cka_csv"], _ana_dir)

            ed_rows = _read_csv_rows(ed_csv)
            cka_rows = _read_csv_rows(cka_csv)

            steps, ed_by_stage, split = _extract_stage_series(ed_rows, value_key="ed_pr", step_key="step")
            stages = sorted(ed_by_stage.keys())

            if "ed" in outputs:
                x_ed, xlabel_ed = _x_from_steps(steps, x_axis)
                xlabel_ed = _override_label(xlabel_ed, plot_cfg, "x_label")
                plot_lines(
                    x=x_ed,
                    series=ed_by_stage,
                    title=_make_title(f"Effective dimension (PR) | {run_name_in} | split={split}", plot_cfg),
                    xlabel=xlabel_ed,
                    ylabel=_override_label("effective dimension (PR)", plot_cfg, "y_label"),
                    out_path=out_dir / "figs" / f"{out_prefix}_ed_pr.{run_name_in}.{split}",
                    emphasize=emphasize,
                    style=style,
                    formats=formats,
                    annotation=(
                        None
                        if not calib_ed_relerr
                        else "calib fp16↔fp32 ED rel.err (mean±sd): "
                        + ", ".join(
                            [
                                f"{st}={m*100:.2f}±{s*100:.2f}%"
                                for st, (m, s) in sorted(calib_ed_relerr.items())
                                if st in set(stages)
                            ]
                        )
                    ),
                )

            pair_steps, cka_by_stage, cka_split = _extract_stage_series(cka_rows, value_key="cka", step_key="step_b")

            if "cka" in outputs:
                x_cka, xlabel_cka = _x_from_steps(pair_steps, x_axis)
                if x_axis == "pair_index" and show_pair_transition:
                    xlabel_cka = "late-phase checkpoint pair index (t→t+1)"
                xlabel_plot = xlabel_cka if x_axis != "step" else "step (ckpt_{t+1})"
                xlabel_plot = _override_label(xlabel_plot, plot_cfg, "x_label")
                plot_lines(
                    x=x_cka,
                    series=cka_by_stage,
                    title=_make_title(f"Linear CKA (consecutive) | {run_name_in} | split={cka_split}", plot_cfg),
                    xlabel=xlabel_plot,
                    ylabel=_override_label("linear CKA", plot_cfg, "y_label"),
                    out_path=out_dir / "figs" / f"{out_prefix}_cka_consecutive.{run_name_in}.{cka_split}",
                    emphasize=emphasize,
                    bands=calib_bands_cka if calib_mode in {"band", "both"} else None,
                    style=style,
                    formats=formats,
                )

    dump_json(
        rp.summary_path(),
        {
            "analysis_id": analysis_id,
            "analysis_ids": analysis_ids,
            "calib_analysis_id": calib_analysis_id,
        },
    )

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()} | analysis_id={analysis_id}")


if __name__ == "__main__":
    raise RuntimeError("Do not run directly. Use scripts/run.py")
