# experiments/exp92_plot_fig3/main.py
from __future__ import annotations

import json
import os
import platform
import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import torch

from path_ssl_stability.artifacts import maybe_store_from_cfg
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.utils import set_seed


def _as_bool(x: Any, *, default: bool = False) -> bool:
    """Parse a bool from YAML/Hydra values.

    Hydra overrides may pass strings (e.g., "false"), where bool("false") is True.
    This helper ensures robust parsing for experiment toggles.
    """

    if x is None:
        return default
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        v = x.strip().lower()
        if v in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if v in {"0", "false", "f", "no", "n", "off"}:
            return False
    raise ValueError(f"cannot parse bool from: {x!r}")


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


def _load_csv_rows(p: Path) -> List[Dict[str, Any]]:
    """Lightweight CSV loader for Fig3 plotting.

    Note: kept local to the experiment to avoid introducing Fig3-specific utilities into src.
    """

    if not p.exists():
        raise FileNotFoundError(str(p))
    with p.open("r", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader]


def _pair_key(*args: Any) -> Tuple[str, str]:
    """Extract checkpoint pair key.

    Supports:
      - dict-like rows with (ckpt_a, ckpt_b) or (a, b)
      - tuple/list pairs (a, b)
      - direct (a, b) arguments

    This keeps Fig3 plotting robust against mixed caller styles.
    """

    if len(args) == 1:
        x = args[0]
        # (a, b)
        if isinstance(x, (tuple, list)) and len(x) == 2:
            a, b = x
            return str(a), str(b)
        # dict-like
        if isinstance(x, dict):
            a = x.get("ckpt_a", x.get("a"))
            b = x.get("ckpt_b", x.get("b"))
            if a is None or b is None:
                raise KeyError("Row is missing checkpoint pair keys (ckpt_a/ckpt_b or a/b).")
            return str(a), str(b)
        raise TypeError(f"_pair_key expected dict or pair, got: {type(x)}")

    if len(args) == 2:
        a, b = args
        return str(a), str(b)

    raise TypeError(f"_pair_key expected 1 or 2 arguments, got {len(args)}")


def _join_by_pair(
    *,
    graph_rows: List[Dict[str, Any]],
    lp_rows: List[Dict[str, Any]],
    graph_prefix: str = "graph.",
    lp_prefix: str = "lp.",
) -> List[Dict[str, Any]]:
    """Inner-join graph metrics and LP metrics by checkpoint-pair."""

    gmap: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in graph_rows:
        gmap[_pair_key(r)] = r
    out: List[Dict[str, Any]] = []
    for r in lp_rows:
        k = _pair_key(r)
        g = gmap.get(k)
        if g is None:
            continue
        merged: Dict[str, Any] = {"ckpt_a": k[0], "ckpt_b": k[1]}
        for kk, vv in g.items():
            if kk in {"ckpt_a", "ckpt_b", "a", "b"}:
                continue
            merged[f"{graph_prefix}{kk}"] = vv
        for kk, vv in r.items():
            if kk in {"ckpt_a", "ckpt_b", "a", "b"}:
                continue
            merged[f"{lp_prefix}{kk}"] = vv
        out.append(merged)
    return out


def _expand(s: str) -> str:
    return os.path.expandvars(os.path.expanduser(str(s)))


def _load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text())


def _parse_id_list(x: Any) -> List[str]:
    """Parse analysis_id(s) from config values.

    Supports:
      - a single string id
      - comma-separated string: "id1,id2"
      - JSON-like list string: "[\"id1\",\"id2\"]"
      - python list/tuple
    """

    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [str(v).strip() for v in x if str(v).strip()]
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return []
        # JSON-like list
        if s.startswith("[") and s.endswith("]"):
            try:
                arr = json.loads(s)
                if isinstance(arr, list):
                    return [str(v).strip() for v in arr if str(v).strip()]
            except Exception:
                pass
        # comma-separated
        if "," in s:
            return [t.strip() for t in s.split(",") if t.strip()]
        return [s]
    return [str(x).strip()] if str(x).strip() else []


def _load_kmeans_partition(*, store: Any, analysis_id: str) -> Dict[str, Any]:
    ana_dir = store.analysis_dir(str(analysis_id))
    p = ana_dir / "kmeans_partition.json"
    if not p.exists():
        raise FileNotFoundError(f"kmeans_partition.json not found for analysis_id={analysis_id}: {p}")
    obj = _load_json(p)
    if not isinstance(obj, dict):
        raise TypeError(f"Invalid kmeans_partition.json format: expected dict: {p}")
    return obj


def _load_kmeans_manifest(*, store: Any, analysis_id: str) -> Dict[str, Any]:
    ana_dir = store.analysis_dir(str(analysis_id))
    p = ana_dir / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"manifest.json not found for analysis_id={analysis_id}: {p}")
    obj = _load_json(p)
    if not isinstance(obj, dict):
        raise TypeError(f"Invalid manifest.json format: expected dict: {p}")
    return obj


def _plot_kmeans_ari_forest(
    *,
    pooled: Dict[int, Dict[str, List[float]]],
    Ks: List[int],
    out_dir: Path,
    paper_filenames: bool,
    figsize: Tuple[float, float],
    export_formats: List[str],
    raster_dpi: int,
    title: str = "",
) -> str:
    """Forest/strip-style plot: y=(K, condition), x=ARI."""

    # Row order: group by K, with Floor then Consecutive.
    rows: List[Tuple[int, str]] = []
    for K in Ks:
        rows.append((K, "floor"))
        rows.append((K, "consecutive"))

    fig, ax = plt.subplots(figsize=figsize, dpi=raster_dpi)

    # y positions: leave small gaps between K blocks for readability.
    y_positions: Dict[Tuple[int, str], float] = {}
    ytick_pos: List[float] = []
    ytick_lab: List[str] = []
    y = 0.0
    gap_between_K = 0.65
    for K in Ks:
        y_positions[(K, "floor")] = y
        ytick_pos.append(y)
        ytick_lab.append(f"K={K}  Init-only (control)")
        y += 1.0
        y_positions[(K, "consecutive")] = y
        ytick_pos.append(y)
        ytick_lab.append(f"K={K}  Adjacent ckpts")
        y += 1.0 + gap_between_K

    rng = np.random.default_rng(0)

    for (K, cond) in rows:
        vals = pooled.get(K, {}).get(cond, [])
        yy = float(y_positions[(K, cond)])
        if not vals:
            continue

        xs = np.asarray(vals, dtype=np.float32)
        # jitter for visibility (small, deterministic)
        jitter = (rng.random(xs.shape[0]) - 0.5) * 0.20
        ys = yy + jitter
        # Visual tuning: keep samples visible but not dominant.
        ax.scatter(xs, ys, s=14, alpha=0.22, linewidths=0)

        med = float(np.median(xs))
        q1 = float(np.quantile(xs, 0.25))
        q3 = float(np.quantile(xs, 0.75))
        ax.plot([q1, q3], [yy, yy], linewidth=2.4)
        ax.scatter([med], [yy], s=60)

    ax.set_yticks(ytick_pos)
    # Do not hardcode fontsize here: rely on rcParams, then force ytick size at the end.
    ax.set_yticklabels(ytick_lab)
    ax.set_xlabel("ARI")
    ax.set_ylim(-0.8, max(ytick_pos) + 0.8)
    ax.set_xlim(-0.05, 1.05)
    if title:
        ax.set_title(title)
    # Reference lines
    ax.axvline(1.0, linewidth=0.8, alpha=0.35)
    ax.axvline(0.0, linewidth=0.8, alpha=0.20)
    ax.grid(True, axis="x", linewidth=0.5, alpha=0.22)

    # Force y tick label size (category labels often render smaller than expected).
    ax.tick_params(axis="y", labelsize=14)

    fig.tight_layout()

    out_base = out_dir / ("fig3a" if paper_filenames else "kmeans_ari_forest")
    outs = _save_figure_multi(fig, out_base=out_base, formats=export_formats, raster_dpi=raster_dpi)
    plt.close(fig)
    return str(outs[0]) if outs else ""


def _plot_kmeans_heatmap_pair(
    *,
    counts: np.ndarray,
    row_order: List[int],
    col_order: List[int],
    out_path_base: Path,
    figsize: Tuple[float, float],
    export_formats: List[str],
    raster_dpi: int,
    title: str = "",
) -> str:
    rr = np.asarray(row_order, dtype=np.int64)
    cc = np.asarray(col_order, dtype=np.int64)
    C0 = counts[np.ix_(rr, cc)].astype(np.float32, copy=False)
    # Row-normalize for interpretability and stable color scaling.
    rs = C0.sum(axis=1, keepdims=True)
    rs = np.where(rs <= 0, 1.0, rs)
    C = C0 / rs

    fig, ax = plt.subplots(figsize=figsize, dpi=raster_dpi)
    im = ax.imshow(C, aspect="equal", interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction")
    ax.set_xlabel("Cluster (B, reordered)")
    ax.set_ylabel("Cluster (A, reordered)")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    fig.tight_layout()
    outs = _save_figure_multi(fig, out_base=out_path_base, formats=export_formats, raster_dpi=raster_dpi)
    plt.close(fig)
    return str(outs[0]) if outs else ""


def _plot_fig3_combined(
    *,
    pooled: Dict[int, Dict[str, List[float]]],
    Ks: List[int],
    counts_floor: np.ndarray,
    counts_cons: np.ndarray,
    row_order_floor: List[int],
    col_order_floor: List[int],
    row_order_cons: List[int],
    col_order_cons: List[int],
    out_dir: Path,
    paper_filenames: bool,
    export_formats: List[str],
    raster_dpi: int,
) -> str:
    """Single Fig3: left ARI forest, right stacked heatmaps (control/top, adjacent/bottom)."""

    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(10.5, 5.2), dpi=raster_dpi)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.22)
    ax_ari = fig.add_subplot(gs[:, 0])
    ax_h_top = fig.add_subplot(gs[0, 1])
    ax_h_bot = fig.add_subplot(gs[1, 1])

    # --- ARI forest (drawn inline on provided axis) ---
    rows: List[Tuple[int, str]] = []
    for K in Ks:
        rows.append((K, "floor"))
        rows.append((K, "consecutive"))

    y_positions: Dict[Tuple[int, str], float] = {}
    ytick_pos: List[float] = []
    ytick_lab: List[str] = []
    y = 0.0
    gap_between_K = 0.65
    for K in Ks:
        y_positions[(K, "floor")] = y
        ytick_pos.append(y)
        ytick_lab.append(f"K={K}  Init-only (control)")
        y += 1.0
        y_positions[(K, "consecutive")] = y
        ytick_pos.append(y)
        ytick_lab.append(f"K={K}  Adjacent ckpts")
        y += 1.0 + gap_between_K

    rng = np.random.default_rng(0)
    for (K, cond) in rows:
        vals = pooled.get(K, {}).get(cond, [])
        yy = float(y_positions[(K, cond)])
        if not vals:
            continue
        xs = np.asarray(vals, dtype=np.float32)
        jitter = (rng.random(xs.shape[0]) - 0.5) * 0.20
        ys = yy + jitter
        color = "#1f77b4" if cond == "consecutive" else "#7f7f7f"
        ax_ari.scatter(xs, ys, s=14, alpha=0.22, linewidths=0, color=color)
        med = float(np.median(xs))
        q1 = float(np.quantile(xs, 0.25))
        q3 = float(np.quantile(xs, 0.75))
        ax_ari.plot([q1, q3], [yy, yy], linewidth=2.4, color=color)
        ax_ari.scatter([med], [yy], s=60, color=color)

    ax_ari.set_yticks(ytick_pos)
    ax_ari.set_yticklabels(ytick_lab)
    ax_ari.tick_params(axis="y", labelsize=14)
    ax_ari.set_xlabel("ARI")
    ax_ari.set_ylim(-0.8, max(ytick_pos) + 0.8)
    ax_ari.set_xlim(-0.05, 1.05)
    ax_ari.axvline(1.0, linewidth=0.8, alpha=0.35)
    ax_ari.axvline(0.0, linewidth=0.8, alpha=0.20)
    ax_ari.grid(True, axis="x", linewidth=0.5, alpha=0.22)
    ax_ari.set_title("k-means ARI")

    # --- Heatmaps (row-normalized) ---
    def _prep(Cnt: np.ndarray, rord: List[int], cord: List[int]) -> np.ndarray:
        rr = np.asarray(rord, dtype=np.int64)
        cc = np.asarray(cord, dtype=np.int64)
        C0 = Cnt[np.ix_(rr, cc)].astype(np.float32, copy=False)
        rs = C0.sum(axis=1, keepdims=True)
        rs = np.where(rs <= 0, 1.0, rs)
        return C0 / rs

    H_top = _prep(counts_floor, row_order_floor, col_order_floor)
    H_bot = _prep(counts_cons, row_order_cons, col_order_cons)

    ax_h_top.imshow(H_top, aspect="equal", interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    ax_h_top.set_title("Init-only (control)")
    ax_h_top.set_xticks([])
    ax_h_top.set_yticks([])

    im_bot = ax_h_bot.imshow(H_bot, aspect="equal", interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    ax_h_bot.set_title("Adjacent ckpts")
    ax_h_bot.set_xticks([])
    ax_h_bot.set_yticks([])

    cbar = fig.colorbar(im_bot, ax=[ax_h_top, ax_h_bot], fraction=0.046, pad=0.03)
    cbar.set_label("Fraction")

    fig.tight_layout()

    out_base = out_dir / ("fig3" if paper_filenames else "kmeans_fig3_combined")
    outs = _save_figure_multi(fig, out_base=out_base, formats=export_formats, raster_dpi=raster_dpi)
    plt.close(fig)
    return str(outs[0]) if outs else ""


def _maybe_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        if np.isnan(v):
            return None
        return v
    except Exception:
        return None


def _row_proto_metric(row: Dict[str, Any], *, proto_mode: str, key: str) -> float | None:
    """Extract prototype metric from an exp33 row.

    Supports both legacy flat fields (proto_turnover, proto_gallery_jaccard)
    and the newer nested structure:
      proto_by_mode[proto_mode][key]
    """
    pm = str(proto_mode or "").lower().strip()
    pbm = row.get("proto_by_mode")
    if pm and isinstance(pbm, dict) and pm in pbm and isinstance(pbm[pm], dict):
        v = pbm[pm].get(key)
        return _maybe_float(v)
    # fallback to flat
    return _maybe_float(row.get(key))


def _load_graph_metrics_rows(*, store: Any, analysis_id: str) -> List[Dict[str, Any]]:
    """Load exp33 graph metrics rows from analysis artifact."""

    ana_dir = store.analysis_dir(str(analysis_id))
    p = ana_dir / "graph_metrics.json"
    if not p.exists():
        raise FileNotFoundError(f"graph_metrics.json not found for analysis_id={analysis_id}: {p}")
    obj = _load_json(p)
    rows = obj.get("rows", [])
    if not isinstance(rows, list):
        raise TypeError(f"Invalid graph_metrics.json format: rows is not a list: {p}")
    return rows


def _load_lp_metrics_rows(*, store: Any, analysis_id: str) -> List[Dict[str, Any]]:
    """Load exp32 LP metrics rows from analysis artifact."""

    ana_dir = store.analysis_dir(str(analysis_id))
    p = ana_dir / "tables" / "fig3a_metrics.csv"
    return _load_csv_rows(p)


def _plot_graph_panels(
    *,
    rows: List[Dict[str, Any]],
    out_dir: Path,
    title_prefix: str,
    plot_flip: bool,
    plot_nmi: bool,
    paper_filenames: bool,
    figsize: Tuple[float, float],
    export_formats: List[str],
    raster_dpi: int,
    boxplot_showfliers: bool,
) -> Dict[str, str]:
    """Write graph-metrics panels from exp33.

    By default (paper_filenames=True), we align panel naming with the paper:
      - flip -> Panel A (fig3_panelA_flip_rate.png)
      - nmi  -> optional (fig3_panelNMI_leiden_nmi.png)

    When paper_filenames=False, we keep legacy filenames:
      - nmi  -> fig3_panelA_leiden_nmi.png
      - flip -> fig3_panelB_leiden_flip_rate.png
    """

    out_dir.mkdir(parents=True, exist_ok=True)

    # Split by pair kind for baseline reference.
    nmi_cons: List[float] = []
    nmi_noise: List[float] = []
    flip_cons: List[float] = []
    flip_noise: List[float] = []
    for r in rows:
        kind = str(r.get("pair_kind") or "consecutive")
        nmi = _maybe_float(r.get("leiden_nmi"))
        fl = _maybe_float(r.get("leiden_flip_rate"))
        if kind == "seed_noise":
            if nmi is not None:
                nmi_noise.append(float(nmi))
            if fl is not None:
                flip_noise.append(float(fl))
        else:
            if nmi is not None:
                nmi_cons.append(float(nmi))
            if fl is not None:
                flip_cons.append(float(fl))

    out: Dict[str, str] = {}

    # Optional: NMI
    if plot_nmi:
        fig_a = plt.figure(figsize=figsize)
        ax = fig_a.add_subplot(1, 1, 1)
        panel_a_base = out_dir / (
            "fig3_panelS1_leiden_nmi" if paper_filenames else "fig3_panelA_leiden_nmi"
        )
        if nmi_cons or nmi_noise:
            data = []
            labels = []
            if nmi_cons:
                data.append(nmi_cons)
                labels.append("Consecutive")
            if nmi_noise:
                data.append(nmi_noise)
                labels.append("Seed-noise")
            ax.boxplot(data, labels=labels, showfliers=boxplot_showfliers)
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel("Similarity")
            ax.set_title((f"{title_prefix} | " if title_prefix else "") + "Partition stability")
        else:
            ax.text(
                0.5,
                0.55,
                "Leiden NMI unavailable\n(install igraph+leidenalg)",
                ha="center",
                va="center",
                fontsize=9,
            )
            ax.axis("off")
        fig_a.tight_layout()
        outs = _save_figure_multi(fig_a, out_base=panel_a_base, formats=export_formats, raster_dpi=raster_dpi)
        plt.close(fig_a)
        out["nmi"] = str(outs[0]) if outs else str(panel_a_base.with_suffix("." + (export_formats[0] if export_formats else "svg")))

    # Optional: flip
    if plot_flip:
        panel_b_base = out_dir / ("fig3_panelA_flip_rate" if paper_filenames else "fig3_panelB_leiden_flip_rate")
        fig_b = plt.figure(figsize=figsize)
        axb = fig_b.add_subplot(1, 1, 1)
        if flip_cons or flip_noise:
            data = []
            labels = []
            if flip_cons:
                data.append(flip_cons)
                labels.append("Consecutive")
            if flip_noise:
                data.append(flip_noise)
                labels.append("Seed-noise")
            axb.boxplot(data, labels=labels, showfliers=boxplot_showfliers)
            axb.set_ylim(0.0, 1.0)
            axb.set_ylabel("Fraction")
            axb.set_title((f"{title_prefix} | " if title_prefix else "") + "Cluster identity changes")
        else:
            axb.text(
                0.5,
                0.55,
                "Flip rate unavailable\n(install igraph+leidenalg)",
                ha="center",
                va="center",
                fontsize=9,
            )
            axb.axis("off")
        fig_b.tight_layout()
        outs = _save_figure_multi(fig_b, out_base=panel_b_base, formats=export_formats, raster_dpi=raster_dpi)
        plt.close(fig_b)
        out["flip"] = str(outs[0]) if outs else str(panel_b_base.with_suffix("." + (export_formats[0] if export_formats else "svg")))

    return out


def _plot_decoupling_panel(
    *,
    joined_rows: List[Dict[str, Any]],
    out_dir: Path,
    title_prefix: str,
    x_key: str,
    figsize: Tuple[float, float],
    export_formats: List[str],
    raster_dpi: int,
) -> str:
    """Optional panel: graph metric vs LP delta (decoupling plot)."""

    out_dir.mkdir(parents=True, exist_ok=True)
    xs = [_maybe_float(r.get(f"graph.{x_key}")) for r in joined_rows]
    ys = [_maybe_float(r.get("lp.delta_ridge_acc")) for r in joined_rows]
    pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    x = np.asarray([p[0] for p in pts], dtype=np.float32) if pts else np.asarray([], dtype=np.float32)
    y = np.asarray([p[1] for p in pts], dtype=np.float32) if pts else np.asarray([], dtype=np.float32)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(1, 1, 1)
    if len(x) > 0:
        ax.scatter(x, y, s=14)
        ax.axhline(0.0, linewidth=1.0)
        ax.set_xlabel(x_key)
        ax.set_ylabel("Δ ridge acc (b - a)")
        ax.set_title(f"{title_prefix} | Decoupling")
    else:
        ax.text(0.5, 0.5, "No joined rows for decoupling plot", ha="center", va="center")
        ax.axis("off")

    # Keep this panel optional; avoid clashing with the paper-default Panel C (scatter).
    out_base = out_dir / "fig3_panelS2_decoupling"
    fig.tight_layout()
    outs = _save_figure_multi(fig, out_base=out_base, formats=export_formats, raster_dpi=raster_dpi)
    plt.close(fig)
    return str(outs[0]) if outs else str(out_base.with_suffix("." + (export_formats[0] if export_formats else "svg")))


def _extract_prototype_gallery_summary(exemplars: Dict[str, Any]) -> Dict[str, Any] | None:
    """Extract prototype-gallery turnover summary from exp40 exemplars.json.

    exp40 writes exemplar information under:
      - exemplars["prototype_gallery"] (new, practical implication)
      - exemplars["unstable_queries"] (legacy)

    We keep exp92 robust by returning None if prototype_gallery is missing.
    """

    if not isinstance(exemplars, dict):
        return None
    pg = exemplars.get("prototype_gallery")
    if not isinstance(pg, dict):
        return None

    turn = pg.get("turnover")
    if not isinstance(turn, dict):
        return None

    # Pair metadata is stored at top-level.
    pair = exemplars.get("pair")
    if not isinstance(pair, dict):
        return None

    a = pair.get("a")
    b = pair.get("b")
    if a is None or b is None:
        return None

    top_m = pg.get("top_m", None)
    res = pg.get("resolution", None)
    survival = turn.get("survival", None)
    turnover = turn.get("turnover", None)

    return {
        "ckpt_a": str(a),
        "ckpt_b": str(b),
        "top_m": int(top_m) if top_m is not None else None,
        "resolution": float(res) if res is not None else None,
        "survival": _maybe_float(survival),
        "turnover": _maybe_float(turnover),
    }


def _plot_prototype_turnover_panels(
    *,
    graph_rows: List[Dict[str, Any]] | None,
    proto_summary: Dict[str, Any] | None,
    out_dir: Path,
    title_prefix: str,
    proto_mode: str,
    plot_turnover: bool,
    plot_scatter: bool,
    paper_filenames: bool,
    figsize: Tuple[float, float],
    export_formats: List[str],
    raster_dpi: int,
    boxplot_showfliers: bool,
) -> Dict[str, str]:
    """Plot structural-propagation panels based on prototype turnover.

    By default, we use distribution-level prototype turnover computed by exp33.
    A legacy single-pair fallback from exp40 is supported only when enabled.
    """

    out_dir.mkdir(parents=True, exist_ok=True)

    # Prefer distribution-level prototype turnover from exp33 rows if available.
    proto_vals_cons: List[float] = []
    proto_vals_noise: List[float] = []
    scatter_pairs: List[Tuple[float, float]] = []

    if graph_rows:
        for r in graph_rows:
            kind = str(r.get("pair_kind") or "consecutive")
            pv = _row_proto_metric(r, proto_mode=proto_mode, key="proto_turnover")
            fv = _maybe_float(r.get("leiden_flip_rate"))
            if kind == "consecutive":
                if pv is not None:
                    proto_vals_cons.append(float(pv))
                if pv is not None and fv is not None:
                    scatter_pairs.append((float(fv), float(pv)))
            elif kind == "seed_noise":
                if pv is not None:
                    proto_vals_noise.append(float(pv))

    out: Dict[str, str] = {}

    if plot_turnover:
        panel_b2_base = out_dir / ("fig3_panelB_proto_turnover" if paper_filenames else "fig3_panelB2_prototype_turnover")
        fig_b2 = plt.figure(figsize=figsize)
        ax = fig_b2.add_subplot(1, 1, 1)
        if proto_vals_cons or proto_vals_noise:
            data = []
            labels = []
            if proto_vals_cons:
                data.append(proto_vals_cons)
                labels.append("Consecutive")
            if proto_vals_noise:
                data.append(proto_vals_noise)
                labels.append("Seed-noise")
            ax.boxplot(data, labels=labels, showfliers=boxplot_showfliers)
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel("Prototype turnover (1 - Jaccard)")
            ax.set_title((f"{title_prefix} | " if title_prefix else "") + f"Prototype turnover ({proto_mode})")
        else:
            # Fallback to legacy single-pair summary from exp40 (if provided)
            turn = proto_summary.get("turnover") if proto_summary else None
            top_m = proto_summary.get("top_m") if proto_summary else None
            if turn is not None:
                ax.bar([0], [float(turn)])
                ax.set_ylim(0.0, 1.0)
                ax.set_xticks([0])
                ax.set_xticklabels([f"top-{top_m}" if top_m is not None else "top-M"])
                ax.set_ylabel("Prototype turnover")
                ax.set_title((f"{title_prefix} | " if title_prefix else "") + "Prototype gallery turnover (single pair)")
            else:
                ax.text(0.5, 0.5, "prototype turnover unavailable", ha="center", va="center")
                ax.axis("off")
        fig_b2.tight_layout()
        outs = _save_figure_multi(fig_b2, out_base=panel_b2_base, formats=export_formats, raster_dpi=raster_dpi)
        plt.close(fig_b2)
        out["proto"] = str(outs[0]) if outs else str(panel_b2_base.with_suffix("." + (export_formats[0] if export_formats else "svg")))

    if plot_scatter:
        panel_c2_base = out_dir / ("fig3_panelC_flip_vs_turnover" if paper_filenames else "fig3_panelC2_flip_vs_turnover")
        fig_c2 = plt.figure(figsize=figsize)
        axc = fig_c2.add_subplot(1, 1, 1)
        if scatter_pairs:
            xs = [p[0] for p in scatter_pairs]
            ys = [p[1] for p in scatter_pairs]
            axc.scatter(xs, ys, s=14)
            axc.set_xlim(0.0, 1.0)
            axc.set_ylim(0.0, 1.0)
            axc.set_xlabel("Leiden flip rate")
            axc.set_ylabel("Prototype turnover (1 - Jaccard)")
            axc.set_title((f"{title_prefix} | " if title_prefix else "") + "Structural propagation")
        else:
            axc.text(0.5, 0.5, "scatter unavailable", ha="center", va="center")
            axc.axis("off")
        fig_c2.tight_layout()
        outs = _save_figure_multi(fig_c2, out_base=panel_c2_base, formats=export_formats, raster_dpi=raster_dpi)
        plt.close(fig_c2)
        out["scatter"] = str(outs[0]) if outs else str(panel_c2_base.with_suffix("." + (export_formats[0] if export_formats else "svg")))

    return out


def _infer_split_name_from_query_set_id(query_set_id: str) -> str:
    # exp02 uses f"{dataset_id}:{split_id}:{split_for_retrieval}"
    parts = str(query_set_id).split(":")
    return parts[-1] if parts else "train"


def _load_h5_image_by_dataset_index(h5_path: Path, ds_idx: int, images_key: str | None = None) -> np.ndarray:
    """Load an RGB uint8 image from an HDF5 dataset by dataset index.

    This is intentionally simple and used only for figure plotting.
    """
    import h5py

    with h5py.File(str(h5_path), "r") as h5:
        if images_key is not None and images_key in h5:
            ds = h5[images_key]
        else:
            # fallback: choose the largest dataset with 3/4 dims
            cands: List[Tuple[int, str]] = []

            def visitor(name, obj):
                if isinstance(obj, h5py.Dataset):
                    try:
                        shape = obj.shape
                        if shape is None or len(shape) not in (3, 4):
                            return
                        n = int(shape[0])
                        if n <= 0:
                            return
                        size = int(np.prod(shape))
                        cands.append((size, name))
                    except Exception:
                        return

            h5.visititems(visitor)
            if not cands:
                raise RuntimeError(f"Could not find image dataset in HDF5: {h5_path}")
            cands.sort(reverse=True, key=lambda x: x[0])
            ds = h5[cands[0][1]]

        x = np.asarray(ds[int(ds_idx)])

    # CHW -> HWC
    if x.ndim == 3 and x.shape[0] in (1, 3) and x.shape[-1] not in (1, 3):
        x = np.transpose(x, (1, 2, 0))
    elif x.ndim == 4:
        x = x[0]
        if x.ndim == 3 and x.shape[0] in (1, 3) and x.shape[-1] not in (1, 3):
            x = np.transpose(x, (1, 2, 0))

    if x.ndim == 2:
        x = np.stack([x, x, x], axis=-1)
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)

    if x.dtype != np.uint8:
        x = np.clip(x, 0, 1)
        x = (x * 255.0).astype(np.uint8)
    return x


def _qc_metrics_rgb_uint8(img: np.ndarray) -> Dict[str, float]:
    """Quick-and-robust patch quality metrics for exemplar selection.

    PCam contains a non-trivial fraction of blank / washed-out / low-information patches.
    We use simple heuristics that are fast and dependency-free:
      - white_frac: fraction of near-white pixels
      - contrast: grayscale standard deviation
      - sharpness: variance of a discrete Laplacian (higher = sharper)
    """

    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 image, got: {img.shape}")
    x = img
    if x.dtype != np.uint8:
        x = np.clip(x, 0, 255).astype(np.uint8)
    g = (0.2989 * x[..., 0] + 0.5870 * x[..., 1] + 0.1140 * x[..., 2]).astype(np.float32)

    # Near-white threshold on grayscale (uint8).
    white_thr = 245.0
    white_frac = float(np.mean(g >= white_thr))

    contrast = float(np.std(g))

    # Discrete Laplacian (4-neighborhood):
    #   0  1  0
    #   1 -4  1
    #   0  1  0
    # Implemented with slicing to avoid extra deps.
    gp = np.pad(g, ((1, 1), (1, 1)), mode="edge")
    lap = (
        gp[1:-1, 2:] + gp[1:-1, :-2] + gp[2:, 1:-1] + gp[:-2, 1:-1] - 4.0 * gp[1:-1, 1:-1]
    )
    sharpness = float(np.var(lap))

    return {"white_frac": white_frac, "contrast": contrast, "sharpness": sharpness}


def _qc_pass(m: Dict[str, float], *, max_white_frac: float, min_contrast: float, min_sharpness: float) -> bool:
    return (
        (m.get("white_frac", 1.0) <= max_white_frac)
        and (m.get("contrast", 0.0) >= min_contrast)
        and (m.get("sharpness", 0.0) >= min_sharpness)
    )


def _struct_pass(
    *,
    common_n: int,
    a_only_n: int,
    b_only_n: int,
    jaccard: float | None,
    min_common: int,
    min_a_only: int,
    min_b_only: int,
    max_jaccard: float,
) -> bool:
    """Structural gating for exemplars.

    Robust to the historical cos=1 issue by avoiding cosine-based criteria.
    Enforces that the exemplar grid is interpretable:
      - Common neighbors exist (shared local structure)
      - Both A-only and B-only exist (non-equivalence)
      - Jaccard is sufficiently low if available
    """

    if common_n < min_common:
        return False
    if a_only_n < min_a_only:
        return False
    if b_only_n < min_b_only:
        return False
    if jaccard is not None and float(jaccard) > float(max_jaccard):
        return False
    return True


def _split_ranked_neighbor_lists(a_list: List[int], b_list: List[int]) -> Tuple[List[int], List[int], List[int]]:
    """Split ranked neighbor lists into common / A-only / B-only.

    Order is preserved within each output list.
    """

    b_set = set(b_list)
    a_set = set(a_list)
    common = [ii for ii in a_list if ii in b_set]
    a_only = [ii for ii in a_list if ii not in b_set]
    b_only = [ii for ii in b_list if ii not in a_set]
    return common, a_only, b_only


def _plot_case_grid(
    *,
    out_base: Path,
    export_formats: List[str],
    raster_dpi: int,
    query_img: np.ndarray,
    neighbors_common: List[np.ndarray],
    neighbors_a_only: List[np.ndarray],
    neighbors_b_only: List[np.ndarray],
    title: str,
) -> None:
    """Plot a 4-row grid: Query / Common / A-only / B-only.

    The figure is intended to make *what changed* obvious at a glance.
    """

    # Keep a fixed column budget so grids are visually comparable.
    k = max(len(neighbors_common), len(neighbors_a_only), len(neighbors_b_only))
    fig, axes = plt.subplots(nrows=4, ncols=1 + k, figsize=(1.6 * (1 + k), 5.9))
    fig.suptitle(title, fontsize=10)

    def _style_border(ax, color: str) -> None:
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(2.0)
            sp.set_edgecolor(color)

    # Query
    axes[0, 0].imshow(query_img)
    axes[0, 0].set_title("Query", fontsize=9)
    axes[0, 0].axis("off")
    _style_border(axes[0, 0], "black")
    for j in range(k):
        axes[0, 1 + j].axis("off")

    # Rows: caller passes split lists.
    rows = [
        ("Common", neighbors_common, "#2ca02c"),  # green
        ("A-only", neighbors_a_only, "#d62728"),  # red
        ("B-only", neighbors_b_only, "#1f77b4"),  # blue
    ]

    for r, (label, imgs, color) in enumerate(rows, start=1):
        axes[r, 0].set_title(label, fontsize=9)
        axes[r, 0].axis("off")
        for j in range(k):
            ax = axes[r, 1 + j]
            if j < len(imgs):
                ax.imshow(imgs[j])
                ax.set_title(f"{j+1}", fontsize=8)
                _style_border(ax, color)
            ax.axis("off")

    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    _save_figure_multi(fig, out_base=out_base, formats=export_formats, raster_dpi=raster_dpi)
    plt.close(fig)


def run(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    # ---- Global matplotlib settings (MICCAI-safe + readable defaults) ----
    # Apply once at the start of plotting to avoid font regressions.
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["pdf.use14corefonts"] = False
    mpl.rcParams["svg.fonttype"] = "none"

    mpl.rcParams["font.size"] = 14
    mpl.rcParams["axes.titlesize"] = 14
    mpl.rcParams["axes.labelsize"] = 14
    mpl.rcParams["xtick.labelsize"] = 13
    mpl.rcParams["ytick.labelsize"] = 14
    mpl.rcParams["legend.fontsize"] = 13

    exp_name = str(cfg.get("exp_name", "exp92_plot_fig3"))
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
    dump_json(rp.meta_path(), {"platform": platform.platform(), "seed": seed})

    store = maybe_store_from_cfg(cfg)

    out_dir = rp.run_dir() / "fig3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Plot controls (paper-first). Keep legacy keys for backward compatibility.
    plot_cfg = cfg.get("plot", {}) or {}
    plot_mode = str(plot_cfg.get("mode", "paper") or "paper").lower().strip()
    if "plot" not in cfg:  # ad-hoc cfg dict (tests/interactive) defaults to legacy
        plot_mode = "legacy"
    outputs = plot_cfg.get("outputs", None)
    if outputs is None:
        # Fallback defaults.
        # - paper: k-means Fig3 only
        # - legacy: historical Fig3 panels
        outputs = ["kmeans_ari", "kmeans_heatmap"] if plot_mode == "paper" else ["flip", "proto", "scatter", "decoupling"]
    outputs = [str(x).strip() for x in (outputs or []) if str(x).strip()]
    outputs_set = set(outputs)

    # Enforce a clean separation between paper and legacy modes.
    # This prevents accidental mixing of old Fig3 (graph/lp/exemplars) with the new k-means Fig3.
    legacy_outputs = {"flip", "nmi", "proto", "scatter", "decoupling", "exemplars"}
    kmeans_outputs = {"kmeans_ari", "kmeans_heatmap"}
    if plot_mode == "paper":
        bad = outputs_set.intersection(legacy_outputs)
        if bad:
            raise ValueError(
                f"plot.mode=paper forbids legacy outputs {sorted(bad)}. "
                f"Use plot.mode=legacy for old Fig3 panels, or remove these outputs."
            )
        if not outputs_set:
            outputs_set = set(kmeans_outputs)
    elif plot_mode == "legacy":
        # Ignore k-means outputs in legacy mode (legacy Fig3 did not depend on exp35).
        outputs_set = outputs_set.difference(kmeans_outputs)
        if not outputs_set:
            outputs_set = {"flip", "proto", "scatter", "decoupling"}

    paper_filenames = (plot_mode == "paper")
    proto_mode = str(plot_cfg.get("proto_mode", "centroid_topm") or "centroid_topm").lower().strip()
    export_cfg = plot_cfg.get("export", {}) or {}
    export_formats = export_cfg.get("formats", ["svg"])
    if isinstance(export_formats, str):
        export_formats = [export_formats]
    export_formats = [str(x).strip().lower() for x in (export_formats or []) if str(x).strip()]
    if not export_formats:
        export_formats = ["svg"]
    fig_cfg = plot_cfg.get("figure", {}) or {}
    dpi = int(_maybe_float(fig_cfg.get("dpi")) or 220)
    raster_dpi = dpi
    figsize_v = fig_cfg.get("figsize", [4.8, 3.6])
    try:
        figsize = (float(figsize_v[0]), float(figsize_v[1]))  # type: ignore[index]
    except Exception:
        figsize = (4.8, 3.6)
    box_cfg = plot_cfg.get("boxplot", {}) or {}
    boxplot_showfliers = _as_bool(box_cfg.get("showfliers", False), default=False)
    titles_cfg = plot_cfg.get("titles", {}) or {}
    title_enabled = _as_bool(titles_cfg.get("enabled", False), default=False)
    title_prefix_user = str(titles_cfg.get("prefix", "") or "").strip()

    # --- Paper Fig3 (k-means) ---
    # This mode is intentionally label-free and does not depend on exp32/exp33.
    kmeans_panel_paths: Dict[str, str] = {}
    if plot_mode == "paper" and (("kmeans_ari" in outputs_set) or ("kmeans_heatmap" in outputs_set)):
        km_ids = _parse_id_list(cfg.get("kmeans_analysis_ids", None))
        if not km_ids:
            # Backward-compatible convenience: auto-discover analysis_ids under artifacts_root/analysis.
            # This is especially useful for plot-only iteration and toy smoke tests.
            ana_root = str(store.root() / "analysis")
            if os.path.isdir(ana_root):
                km_ids = sorted(
                    d for d in os.listdir(ana_root)
                    if d.startswith("analysis_") and os.path.isdir(os.path.join(ana_root, d))
                )
        if not km_ids:
            raise ValueError(
                "kmeans_analysis_ids is required when outputs include kmeans_ari/kmeans_heatmap. "
                "Provide it via env KMEANS_ANALYSIS_IDS, directly in config, or ensure artifacts_root/analysis contains analysis_*."
            )
        # pool across analysis_ids
        pooled: Dict[int, Dict[str, List[float]]] = {}
        Ks_union: List[int] = []
        repK: int | None = None
        for aid in km_ids:
            man = _load_kmeans_manifest(store=store, analysis_id=aid)
            part = _load_kmeans_partition(store=store, analysis_id=aid)
            ks = [int(x) for x in (part.get("Ks") or [])]
            if not ks:
                raise ValueError(f"kmeans_partition.json missing 'Ks' for analysis_id={aid}")
            for K in ks:
                if K not in Ks_union:
                    Ks_union.append(K)
            floor = part.get("floor_ari", {}) or {}
            consec = part.get("consecutive_ari", {}) or {}
            for K in ks:
                k = int(K)
                pooled.setdefault(k, {}).setdefault("floor", []).extend([float(v) for v in (floor.get(str(k)) or [])])
                pooled.setdefault(k, {}).setdefault("consecutive", []).extend(
                    [float(v) for v in (consec.get(str(k)) or [])]
                )

            if repK is None:
                hm = man.get("heatmap", {}) or {}
                repK = int(hm.get("representative_K", 20))

        Ks_union = sorted(Ks_union)
        km_plot_cfg = plot_cfg.get("kmeans", {}) or {}
        repK_cfg = km_plot_cfg.get("representative_K", None)
        if repK_cfg is not None:
            try:
                repK = int(repK_cfg)
            except Exception:
                pass
        if repK is None:
            repK = 20

        if "kmeans_ari" in outputs_set:
            kmeans_panel_paths["kmeans_ari"] = _plot_kmeans_ari_forest(
                pooled=pooled,
                Ks=Ks_union,
                out_dir=out_dir,
                paper_filenames=paper_filenames,
                figsize=figsize,
                export_formats=export_formats,
                raster_dpi=raster_dpi,
                title="" if not title_enabled else ((title_prefix_user + " ") if title_prefix_user else "") + "k-means ARI",
            )

        if "kmeans_heatmap" in outputs_set:
            # Use the first analysis_id for heatmaps (visual aid only).
            aid0 = km_ids[0]
            ana_dir = store.analysis_dir(str(aid0))
            pf = ana_dir / f"heatmap_floor_K{repK}.json"
            pc = ana_dir / f"heatmap_consecutive_K{repK}.json"
            if not pf.exists() or not pc.exists():
                raise FileNotFoundError(
                    f"heatmap json(s) not found for repK={repK} under analysis_id={aid0}: {pf} {pc}"
                )
            hf = _load_json(pf)
            hc = _load_json(pc)
            C_f = np.asarray(hf.get("counts", []), dtype=np.int64)
            C_c = np.asarray(hc.get("counts", []), dtype=np.int64)
            kmeans_panel_paths["kmeans_heatmap_floor"] = _plot_kmeans_heatmap_pair(
                counts=C_f,
                row_order=[int(x) for x in hf.get("row_order", list(range(C_f.shape[0])))],
                col_order=[int(x) for x in hf.get("col_order", list(range(C_f.shape[1])))],
                out_path_base=out_dir / ("fig3b_floor" if paper_filenames else f"kmeans_heatmap_floor_K{repK}"),
                figsize=figsize,
                export_formats=export_formats,
                raster_dpi=raster_dpi,
                title=f"Init-only (control, K={repK})" if title_enabled else "Init-only (control)",
            )
            kmeans_panel_paths["kmeans_heatmap_consecutive"] = _plot_kmeans_heatmap_pair(
                counts=C_c,
                row_order=[int(x) for x in hc.get("row_order", list(range(C_c.shape[0])))],
                col_order=[int(x) for x in hc.get("col_order", list(range(C_c.shape[1])))],
                out_path_base=out_dir / (
                    "fig3b_consecutive" if paper_filenames else f"kmeans_heatmap_consecutive_K{repK}"
                ),
                figsize=figsize,
                export_formats=export_formats,
                raster_dpi=raster_dpi,
                title=f"Adjacent ckpts (t vs t+1, K={repK})" if title_enabled else "Adjacent ckpts",
            )

            # Also emit a single combined Fig3 (left: ARI, right: stacked heatmaps).
            if "kmeans_ari" in outputs_set:
                kmeans_panel_paths["kmeans_fig3_combined"] = _plot_fig3_combined(
                    pooled=pooled,
                    Ks=Ks_union,
                    counts_floor=C_f,
                    counts_cons=C_c,
                    row_order_floor=[int(x) for x in hf.get("row_order", list(range(C_f.shape[0])))],
                    col_order_floor=[int(x) for x in hf.get("col_order", list(range(C_f.shape[1])))],
                    row_order_cons=[int(x) for x in hc.get("row_order", list(range(C_c.shape[0])))],
                    col_order_cons=[int(x) for x in hc.get("col_order", list(range(C_c.shape[1])))],
                    out_dir=out_dir,
                    paper_filenames=paper_filenames,
                    export_formats=export_formats,
                    raster_dpi=raster_dpi,
                )

        # If only k-means panels are requested, we can finish early (no dataset access needed).
        if outputs_set.issubset({"kmeans_ari", "kmeans_heatmap"}):
            dump_json(
                rp.run_dir() / "fig3_pointer.json",
                {
                    "kmeans_analysis_ids": km_ids,
                    "fig_dir": str(out_dir),
                    "panel_paths": kmeans_panel_paths,
                },
            )
            if bool(cfg.get("write_done_file", True)):
                (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")
            print(f"[DONE] {rp.run_dir()}")
            return

    plot_exemplars_default = (("plot" not in cfg) and bool(cfg.get("eval_id", "")))
    plot_exemplars = _as_bool(cfg.get("plot_exemplars", plot_exemplars_default), default=bool(plot_exemplars_default))
    plot_prototype_gallery = _as_bool(cfg.get("plot_prototype_gallery", False), default=False)
    eval_id = str(cfg.get("eval_id", "")).strip()
    exemplars: Dict[str, Any] | None = None
    eval_dir: Path | None = None
    ex_path: Path | None = None
    if plot_exemplars or plot_prototype_gallery:
        if not eval_id:
            raise ValueError("eval_id is required when plot_exemplars=true or plot_prototype_gallery=true")
        eval_dir = store.eval_dir(eval_id)
        ex_path = eval_dir / "exemplars.json"
        if not ex_path.exists():
            raise FileNotFoundError(
                f"exemplars.json not found: {ex_path}. Run exp40_exemplars first (or disable plot_exemplars)."
            )
        exemplars = _load_json(ex_path)

    # Optional: exp33 graph metrics panels
    graph_analysis_id = str(cfg.get("graph_analysis_id", "")).strip()
    graph_panel_paths: Dict[str, str] = {}
    graph_rows: List[Dict[str, Any]] | None = None
    if graph_analysis_id and ("flip" in outputs_set or "nmi" in outputs_set or "proto" in outputs_set or "scatter" in outputs_set or "decoupling" in outputs_set):
        graph_rows = _load_graph_metrics_rows(store=store, analysis_id=graph_analysis_id)
        graph_panel_paths = _plot_graph_panels(
            rows=graph_rows,
            out_dir=out_dir,
            title_prefix=(
                (title_prefix_user + " ") if title_prefix_user else ""
            )
            + (f"graph_analysis={graph_analysis_id}" if title_enabled else ""),
            plot_flip=("flip" in outputs_set),
            plot_nmi=("nmi" in outputs_set),
            paper_filenames=paper_filenames,
            figsize=figsize,
            export_formats=export_formats,
            raster_dpi=raster_dpi,
            boxplot_showfliers=boxplot_showfliers,
        )

    # Optional: practical implication panels based on exp40 prototype gallery.
    proto_panel_paths: Dict[str, str] = {}
    proto_summary = _extract_prototype_gallery_summary(exemplars) if (plot_prototype_gallery and exemplars) else None
    # For the paper Fig3, prefer exp33 distribution-level prototype turnover if present.
    has_proto_in_graph = False
    if graph_rows is not None:
        for r in graph_rows:
            if _row_proto_metric(r, proto_mode=proto_mode, key="proto_turnover") is not None:
                has_proto_in_graph = True
                break
    if ("proto" in outputs_set or "scatter" in outputs_set) and (has_proto_in_graph or (proto_summary is not None)):
        proto_panel_paths = _plot_prototype_turnover_panels(
            graph_rows=graph_rows,
            proto_summary=proto_summary,
            out_dir=out_dir,
            title_prefix=(
                (title_prefix_user + " ") if title_prefix_user else ""
            )
            + (f"eval={eval_id}" if (title_enabled and eval_id) else (f"graph_analysis={graph_analysis_id}" if title_enabled else "")),
            proto_mode=proto_mode,
            plot_turnover=("proto" in outputs_set),
            plot_scatter=("scatter" in outputs_set),
            paper_filenames=paper_filenames,
            figsize=figsize,
            export_formats=export_formats,
            raster_dpi=raster_dpi,
            boxplot_showfliers=boxplot_showfliers,
        )

    # Optional: Panel decoupling (requires exp32 + exp33)
    lp_analysis_id = str(cfg.get("lp_analysis_id", "")).strip()
    decouple_cfg = cfg.get("decouple", {}) or {}
    decouple_x = str(decouple_cfg.get("x", "leiden_nmi"))
    decouple_path: str | None = None
    if ("decoupling" in outputs_set) and graph_analysis_id and lp_analysis_id:
        # Reuse loaded graph_rows if available.
        g_rows2 = graph_rows if graph_rows is not None else _load_graph_metrics_rows(store=store, analysis_id=graph_analysis_id)
        lp_rows = _load_lp_metrics_rows(store=store, analysis_id=lp_analysis_id)
        joined = _join_by_pair(graph_rows=g_rows2, lp_rows=lp_rows)
        decouple_path = _plot_decoupling_panel(
            joined_rows=joined,
            out_dir=out_dir,
            title_prefix=(
                (title_prefix_user + " ") if title_prefix_user else ""
            )
            + (f"graph={graph_analysis_id} lp={lp_analysis_id}" if title_enabled else ""),
            x_key=decouple_x,
            figsize=figsize,
            export_formats=export_formats,
            raster_dpi=raster_dpi,
        )

    # For now, exemplar is optional and handled only when explicitly enabled.
    if not plot_exemplars:
        dump_json(
            rp.run_dir() / "fig3_pointer.json",
            {
                "kmeans_analysis_ids": _parse_id_list(cfg.get("kmeans_analysis_ids", None)) or None,
                "graph_analysis_id": graph_analysis_id or None,
                "lp_analysis_id": lp_analysis_id or None,
                "fig_dir": str(out_dir),
                "panel_paths": {
                    **kmeans_panel_paths,
                    **graph_panel_paths,
                    **proto_panel_paths,
                    **({"decoupling": decouple_path} if decouple_path else {}),
                },
                "exemplar": None,
            },
        )

        if graph_analysis_id:
            dump_json(
                rp.run_dir() / "fig3_graph_pointer.json",
                {"graph_analysis_id": graph_analysis_id, "graph_panel_paths": graph_panel_paths},
            )

        if bool(cfg.get("write_done_file", True)):
            (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

        print(f"[DONE] {rp.run_dir()}")
        return

    # Resolve dataset access (PCam H5)
    paths_cfg = cfg.get("paths", {}) or {}
    pcam_h5_dir = Path(_expand(paths_cfg.get("pcam_h5_dir", "")))
    if not pcam_h5_dir.exists():
        raise FileNotFoundError(
            "paths.pcam_h5_dir is required for Fig3 plotting and must exist. "
            "(It should contain PCam .h5 files.)"
        )
    images_key = paths_cfg.get("images_key", None)

    # Choose an H5 file
    h5s = sorted([p for p in pcam_h5_dir.glob("*.h5")])
    if not h5s:
        raise FileNotFoundError(f"No .h5 found under paths.pcam_h5_dir: {pcam_h5_dir}")
    # Heuristic: pick the one containing 'pcam' if exists
    h5_path = None
    for p in h5s:
        if "pcam" in p.name.lower():
            h5_path = p
            break
    if h5_path is None:
        h5_path = h5s[0]

    # Map cache indices -> dataset indices
    ctx = exemplars.get("context", {})
    split_id = str(ctx.get("split_id"))
    if not split_id:
        raise RuntimeError("exemplars.context.split_id is missing")

    # Canonical split storage is handled by src/path_ssl_stability/splits.py
    # and stored under: artifacts/splits/{split_id}/indices.pt
    root = Path(getattr(store, "root_dir", "artifacts"))
    split_indices_path = root / "splits" / split_id / "indices.pt"
    if not split_indices_path.exists():
        raise FileNotFoundError(f"split indices.pt not found: {split_indices_path}")

    indices_obj = torch.load(str(split_indices_path), map_location="cpu", weights_only=False)
    query_set_id = str(ctx.get("query_set_id", ""))
    split_name = _infer_split_name_from_query_set_id(query_set_id) or str(cfg.get("split", "train"))
    if split_name not in indices_obj:
        raise KeyError(f"split '{split_name}' not found in indices.pt. Keys={list(indices_obj.keys())}")
    split_ds_indices = np.asarray(indices_obj[split_name]).astype(np.int64)

    pair = exemplars.get("pair", {})
    a = str(pair.get("a"))
    b = str(pair.get("b"))
    k = int(exemplars.get("k", 10))

    # Prefer candidate pools if available (exp40 now writes larger pools for quality filtering).
    cand_idx = exemplars.get("candidate_indices", None)
    cand_perq = exemplars.get("candidate_per_query_jaccard", None)
    cand_neigh = exemplars.get("candidate_neighbors", None)
    if isinstance(cand_idx, list) and isinstance(cand_neigh, dict):
        q_idx_list = [int(i) for i in cand_idx]
        perq = cand_perq if isinstance(cand_perq, list) else [None for _ in q_idx_list]
        neigh = cand_neigh
    else:
        q_idx_list = [int(i) for i in exemplars.get("query_indices", [])]
        perq = exemplars.get("per_query_jaccard", [])
        neigh = exemplars.get("neighbors", {})

    neigh_a = neigh.get(a, [])
    neigh_b = neigh.get(b, [])

    # Select a small number of good-quality exemplar cases.
    ex_plot_cfg = cfg.get("exemplar", {}) or {}
    n_cases = int(ex_plot_cfg.get("n_cases", 1))
    max_candidates_use = int(ex_plot_cfg.get("max_candidates_use", 64))
    qc_cfg = ex_plot_cfg.get("qc", {}) or {}
    max_white_frac = float(qc_cfg.get("max_white_frac", 0.75))
    min_contrast = float(qc_cfg.get("min_contrast", 12.0))
    min_sharpness = float(qc_cfg.get("min_sharpness", 40.0))

    # Structural criteria (avoid uninformative exemplars and reduce cherry-pick risk).
    struct_cfg = ex_plot_cfg.get("struct", {}) or {}
    min_common = int(struct_cfg.get("min_common", 1))
    min_a_only = int(struct_cfg.get("min_a_only", 1))
    min_b_only = int(struct_cfg.get("min_b_only", 1))
    max_jaccard = float(struct_cfg.get("max_jaccard", 0.6))

    # Optional pair-level gating (requires exp33 + exp32 outputs).
    pair_cfg = ex_plot_cfg.get("pair", {}) or {}
    require_pair_metrics = bool(pair_cfg.get("require", False))
    min_pair_flip = float(pair_cfg.get("min_flip_rate", 0.0))
    max_lp_delta = float(pair_cfg.get("max_lp_delta", 1e9))

    pair_gate: Dict[str, Any] = {
        "require": require_pair_metrics,
        "min_flip_rate": min_pair_flip,
        "max_lp_delta": max_lp_delta,
        "pair_flip_rate": None,
        "lp_delta": None,
        "ok": True,
        "reason": None,
    }

    if require_pair_metrics:
        if not (graph_analysis_id and lp_analysis_id):
            pair_gate["ok"] = False
            pair_gate["reason"] = "pair.require=true but graph_analysis_id/lp_analysis_id missing"
        else:
            # Retrieve pair-level flip_rate from exp33 and lp delta from exp32, using the same join key.
            g_rows = _load_graph_metrics_rows(store=store, analysis_id=graph_analysis_id)
            lp_rows = _load_lp_metrics_rows(store=store, analysis_id=lp_analysis_id)
            joined_rows = _join_by_pair(graph_rows=g_rows, lp_rows=lp_rows)
            key = _pair_key(a, b)
            row = next((r for r in joined_rows if _pair_key(r) == key), None)
            if row is None:
                pair_gate["ok"] = False
                pair_gate["reason"] = f"pair metrics not found for ({a},{b})"
            else:
                pair_gate["pair_flip_rate"] = row.get("graph.leiden_flip_rate")
                # LP delta key in exp32 csv is delta_ridge_acc.
                pair_gate["lp_delta"] = row.get("lp.delta_ridge_acc")
                try:
                    flip_v = float(pair_gate["pair_flip_rate"]) if pair_gate["pair_flip_rate"] is not None else None
                    lp_d = float(pair_gate["lp_delta"]) if pair_gate["lp_delta"] is not None else None
                except Exception:
                    flip_v, lp_d = None, None
                if flip_v is None or flip_v < min_pair_flip:
                    pair_gate["ok"] = False
                    pair_gate["reason"] = "pair flip_rate below threshold or missing"
                if lp_d is None or abs(lp_d) > max_lp_delta:
                    pair_gate["ok"] = False
                    pair_gate["reason"] = "|lp delta| above threshold or missing"

    out_dir = rp.run_dir() / "fig3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Candidate selection: structural gating -> image QC.
    # Structural gating makes the exemplar interpretable (Common/A-only/B-only are non-empty),
    # while QC avoids blank/washed-out/blurry patches common in PCam.
    qc_rows: List[Dict[str, Any]] = []
    selected_pos: List[int] = []
    selected_stage: str = "skipped"

    relax_cfg = ex_plot_cfg.get("relax_qc", {}) or {}
    stage1_max_white_frac = float(relax_cfg.get("stage1_max_white_frac", 0.85))
    stage1_min_contrast = float(relax_cfg.get("stage1_min_contrast", 8.0))
    stage1_min_sharpness = float(relax_cfg.get("stage1_min_sharpness", 25.0))

    if not pair_gate.get("ok", True):
        # Keep the run informative: do not crash; record why exemplars were skipped.
        dump_json(out_dir / "exemplar_qc.json", {"pair_gate": pair_gate, "rows": [], "selected_pos": []})
        print(f"[WARN] exemplar skipped due to pair_gate: {pair_gate.get('reason')}")
        selected_pos = []
    else:
        for pos, q_idx in enumerate(q_idx_list[:max_candidates_use]):
            # neighbors are cache indices into the same split
            a_list = [int(x) for x in neigh_a[pos]] if pos < len(neigh_a) else []
            b_list = [int(x) for x in neigh_b[pos]] if pos < len(neigh_b) else []
            common_idx, a_only_idx, b_only_idx = _split_ranked_neighbor_lists(a_list, b_list)

            jv = None
            if pos < len(perq) and perq[pos] is not None:
                jv = _maybe_float(perq[pos])

            struct_ok = _struct_pass(
                common_n=len(common_idx),
                a_only_n=len(a_only_idx),
                b_only_n=len(b_only_idx),
                jaccard=jv,
                min_common=min_common,
                min_a_only=min_a_only,
                min_b_only=min_b_only,
                max_jaccard=max_jaccard,
            )

            ds_q = int(split_ds_indices[int(q_idx)])
            img = _load_h5_image_by_dataset_index(h5_path, ds_q, images_key=images_key)
            m = _qc_metrics_rgb_uint8(img)
            qc_ok = _qc_pass(m, max_white_frac=max_white_frac, min_contrast=min_contrast, min_sharpness=min_sharpness)
            qc_ok_relaxed = _qc_pass(
                m,
                max_white_frac=stage1_max_white_frac,
                min_contrast=stage1_min_contrast,
                min_sharpness=stage1_min_sharpness,
            )

            m_row = {
                "pos": int(pos),
                "q_idx": int(q_idx),
                "ds_idx": int(ds_q),
                "common_n": int(len(common_idx)),
                "a_only_n": int(len(a_only_idx)),
                "b_only_n": int(len(b_only_idx)),
                "struct_ok": bool(struct_ok),
                "qc_ok": bool(qc_ok),
                "qc_ok_relaxed": bool(qc_ok_relaxed),
                **m,
            }
            if jv is not None:
                m_row["jaccard"] = jv
            qc_rows.append(m_row)

            # Do not select here; we run a deterministic relax schedule after collecting rows.

    if pair_gate.get("ok", True):
        # Deterministic relax schedule.
        # stage0: struct + qc
        stage0 = [r["pos"] for r in qc_rows if r.get("struct_ok") and r.get("qc_ok")]
        if stage0:
            selected_pos = stage0[:n_cases]
            selected_stage = "stage0_struct_qc"
        else:
            # stage1: struct + relaxed qc
            stage1 = [r["pos"] for r in qc_rows if r.get("struct_ok") and r.get("qc_ok_relaxed")]
            if stage1:
                selected_pos = stage1[:n_cases]
                selected_stage = "stage1_struct_qc_relaxed"
            else:
                # stage2: struct only + qc (should be empty if stage0 empty, but keep explicit)
                stage2 = [r["pos"] for r in qc_rows if r.get("struct_ok") and r.get("qc_ok")]
                if stage2:
                    selected_pos = stage2[:n_cases]
                    selected_stage = "stage2_struct_only_qc"
                else:
                    # stage3: struct only + relaxed qc
                    stage3 = [r["pos"] for r in qc_rows if r.get("struct_ok") and r.get("qc_ok_relaxed")]
                    if stage3:
                        selected_pos = stage3[:n_cases]
                        selected_stage = "stage3_struct_only_qc_relaxed"
                    else:
                        # stage4: fallback (top-ranked candidates)
                        selected_pos = list(range(min(n_cases, len(q_idx_list))))
                        selected_stage = "stage4_fallback"

    # Save QC log for debugging / reproducibility.
    dump_json(
        out_dir / "exemplar_qc.json",
        {
            "qc_cfg": qc_cfg,
            "relax_qc": relax_cfg,
            "struct_cfg": struct_cfg,
            "pair_gate": pair_gate,
            "rows": qc_rows,
            "selected_pos": selected_pos,
            "selected_stage": selected_stage,
        },
    )

    for case_id, pos in enumerate(selected_pos):
        q_idx = int(q_idx_list[pos])
        ds_q = int(split_ds_indices[q_idx])
        query_img = _load_h5_image_by_dataset_index(h5_path, ds_q, images_key=images_key)

        # neighbors are cache indices into the same split
        a_list = [int(x) for x in neigh_a[pos]] if pos < len(neigh_a) else []
        b_list = [int(x) for x in neigh_b[pos]] if pos < len(neigh_b) else []

        common_idx, a_only_idx, b_only_idx = _split_ranked_neighbor_lists(a_list, b_list)

        imgs_common = [
            _load_h5_image_by_dataset_index(h5_path, int(split_ds_indices[ii]), images_key=images_key) for ii in common_idx
        ]
        imgs_a_only = [
            _load_h5_image_by_dataset_index(h5_path, int(split_ds_indices[ii]), images_key=images_key) for ii in a_only_idx
        ]
        imgs_b_only = [
            _load_h5_image_by_dataset_index(h5_path, int(split_ds_indices[ii]), images_key=images_key) for ii in b_only_idx
        ]

        j = float(perq[pos]) if pos < len(perq) and perq[pos] is not None else float("nan")
        title = f"eval={eval_id}  pair=({a} vs {b})  k={k}  q={q_idx}  J={j:.3f}"
        out_base = out_dir / f"case_{case_id:02d}_q{q_idx}"
        _plot_case_grid(
            out_base=out_base,
            export_formats=export_formats,
            raster_dpi=raster_dpi,
            query_img=query_img,
            neighbors_common=imgs_common,
            neighbors_a_only=imgs_a_only,
            neighbors_b_only=imgs_b_only,
            title=title,
        )

    dump_json(
        rp.run_dir() / "fig3_pointer.json",
        {
            "graph_analysis_id": graph_analysis_id or None,
            "lp_analysis_id": lp_analysis_id or None,
            "fig_dir": str(out_dir),
            "panel_paths": {
                **graph_panel_paths,
                **proto_panel_paths,
                **({"panelC": decouple_path} if decouple_path else {}),
            },
            "exemplar": {
                "eval_id": eval_id,
                "eval_dir": str(eval_dir) if eval_dir is not None else None,
                "exemplars": str(ex_path) if ex_path is not None else None,
            },
        },
    )

    if graph_analysis_id:
        dump_json(
            rp.run_dir() / "fig3_graph_pointer.json",
            {"graph_analysis_id": graph_analysis_id, "graph_panel_paths": graph_panel_paths},
        )

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")

    print(f"[DONE] {rp.run_dir()}")
