# experiments/exp81_plot_loss_window/main.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    import json

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _loss_series_from_rows(rows: Iterable[Mapping[str, Any]]) -> Tuple[List[int], List[float]]:
    """Extract (step, loss) arrays from train_log rows.

    We accept rows where `step` and `loss` are present.
    If a step appears multiple times, the last value wins.
    """

    step_to_loss: Dict[int, float] = {}
    for r in rows:
        if "step" not in r or "loss" not in r:
            continue
        try:
            s = int(r["step"])
            v = float(r["loss"])
        except Exception:
            continue
        step_to_loss[s] = v

    steps = sorted(step_to_loss.keys())
    losses = [step_to_loss[s] for s in steps]
    return steps, losses


def _mean_series(series: List[Tuple[List[int], List[float]]]) -> Tuple[List[int], List[float]]:
    """Compute mean loss across runs on the intersection of available steps."""

    if not series:
        return [], []

    step_sets = [set(s) for s, _ in series]
    common_steps = sorted(set.intersection(*step_sets))
    if not common_steps:
        # Fallback: if steps are not aligned, use the smallest step-set.
        common_steps = sorted(min(step_sets, key=len))

    dicts = [{s: v for s, v in zip(steps, losses)} for steps, losses in series]
    mean_losses: List[float] = []
    for s in common_steps:
        vals = [d[s] for d in dicts if s in d]
        mean_losses.append(sum(vals) / float(len(vals)))
    return common_steps, mean_losses


def run(cfg: Dict[str, Any]) -> None:
    """Render a supplementary loss plot with a highlighted late-phase window."""

    out_root = Path(str(cfg["output_root"])) / str(cfg["exp_name"]) / str(cfg["run_name"])
    out_dir = out_root / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    input_root = Path(str(cfg.get("input_root", "")))
    input_runs = cfg.get("input_runs", [])
    if not isinstance(input_runs, list) or len(input_runs) == 0:
        raise ValueError("exp81 requires non-empty input_runs (list of pretrain run names)")

    # ---- load per-run loss series ----
    series: List[Tuple[List[int], List[float]]] = []
    for rn in input_runs:
        run_dir = input_root / str(rn)
        log_path = run_dir / "train_log.jsonl"
        if not log_path.exists():
            raise FileNotFoundError(f"train_log.jsonl not found: {log_path}")
        rows = _read_jsonl(log_path)
        steps, losses = _loss_series_from_rows(rows)
        if len(steps) == 0:
            raise ValueError(f"No (step, loss) rows found in: {log_path}")
        series.append((steps, losses))

    mean_steps, mean_losses = _mean_series(series)

    plot_cfg = cfg.get("plot", {}) or {}
    window_cfg = (plot_cfg.get("window") or {})
    start_step = window_cfg.get("start_step", None)
    end_step = window_cfg.get("end_step", None)
    shade = bool(window_cfg.get("shade", True))
    show_seeds = bool(plot_cfg.get("show_seeds", True))
    show_mean = bool(plot_cfg.get("show_mean", True))
    with_grid = bool(plot_cfg.get("with_grid", True))
    dpi = int(plot_cfg.get("dpi", 200))
    title = str(plot_cfg.get("title", "Training loss (late-phase window)"))

    out_cfg = cfg.get("out", {}) or {}
    out_path = out_dir / str(out_cfg.get("filename", "loss_window.png"))

    plt.figure(dpi=dpi)

    if show_seeds:
        for (steps, losses) in series:
            plt.plot(steps, losses, linewidth=1.0, alpha=0.35)

    if show_mean and len(mean_steps) > 0:
        plt.plot(mean_steps, mean_losses, linewidth=2.0)

    if start_step is not None and end_step is not None:
        try:
            xs = int(start_step)
            xe = int(end_step)
        except Exception:
            xs, xe = None, None
        if xs is not None and xe is not None:
            if shade:
                lo, hi = (xs, xe) if xs <= xe else (xe, xs)
                plt.axvspan(lo, hi, alpha=0.15)
            else:
                plt.axvline(x=xs, linestyle="--", linewidth=1.2)
                plt.axvline(x=xe, linestyle="--", linewidth=1.2)

    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title(title)
    if with_grid:
        plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    if bool(cfg.get("write_done_file", True)):
        (out_root / "DONE").write_text("ok\n", encoding="utf-8")
