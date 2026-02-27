from __future__ import annotations

import json
from pathlib import Path


def _write_eval_run(
    run_dir: Path,
    pretrain_run_dir: Path,
    ckpt_steps: list[int],
    plateau_step: int,
) -> None:
    """Create a minimal exp20-like run_dir for exp90 input."""
    run_dir.mkdir(parents=True)

    # Pretend ckpts live under the pretrain run_dir.
    ckpt_dir = pretrain_run_dir / "ckpts"
    ckpt_dir.mkdir(parents=True)
    (pretrain_run_dir / "plateau.json").write_text(
        json.dumps({"plateau_step": int(plateau_step)}),
        encoding="utf-8",
    )

    ckpt_list = {
        "ckpt_dir": str(ckpt_dir),
        "selected": [
            {"name": f"step_{s:06d}.pt", "step": int(s)} for s in ckpt_steps
        ],
    }
    (run_dir / "ckpt_list.json").write_text(json.dumps(ckpt_list), encoding="utf-8")

    # Consecutive pairs: a->b for step i-1 -> i
    pairs = []
    for a, b in zip(ckpt_steps[:-1], ckpt_steps[1:]):
        pairs.append(
            {
                "a": f"step_{a:06d}.pt",
                "b": f"step_{b:06d}.pt",
                "by_k": {
                    "10": {"jaccard": 0.5, "spearman": 0.25},
                    "20": {"jaccard": 0.4, "spearman": 0.2},
                },
            }
        )

    payload = {
        "layer": "stage4",
        "split": "val",
        "pair_mode": "consecutive",
        "pairs": pairs,
        "pretrain_id": "exp10_ssl_pretrain/dummy",
        "indices_hash": "hash_dummy",
    }
    (run_dir / "retrieval_metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_exp90_defaults_to_window_relative_index_when_steps_differ(tmp_path: Path) -> None:
    """exp90_plot_fig1 should not require identical absolute steps across runs.

    In production, each seed may have a slightly different selected ckpt window.
    The default x-axis is window-relative index (centered), which avoids any
    interpretation tied to early stopping / plateau criteria.
    """

    pretrain_root = tmp_path / "results" / "exp10_ssl_pretrain"
    pre0 = pretrain_root / "seed0"
    pre1 = pretrain_root / "seed1"

    run0 = tmp_path / "eval__seed0"
    run1 = tmp_path / "eval__seed1"

    # Same number of ckpts around plateau, but shifted in absolute step.
    _write_eval_run(run0, pre0, ckpt_steps=[90, 100, 110], plateau_step=100)
    _write_eval_run(run1, pre1, ckpt_steps=[190, 200, 210], plateau_step=200)

    from experiments.exp90_plot_fig1.main import run

    out_root = tmp_path / "out"
    cfg = {
        "output_root": str(out_root),
        "run_name": "fig1_test_rel",
        "append_timestamp": False,
        "input_run_dirs": [str(run0), str(run1)],
        "plot": {"metric": "both", "ks": [10, 20], "show_seeds": False, "dpi": 72},
        "write_done_file": True,
    }
    run(cfg)

    figs_dir = out_root / "exp90_plot_fig1" / "fig1_test_rel" / "figs"
    # Vector-first export: SVG is the default. PNG may also be enabled.
    assert (figs_dir / "fig1_jaccard_k10.svg").exists() or (figs_dir / "fig1_jaccard_k10.png").exists()
    assert (figs_dir / "fig1_spearman_k20.svg").exists() or (figs_dir / "fig1_spearman_k20.png").exists()

    summary = json.loads(
        (out_root / "exp90_plot_fig1" / "fig1_test_rel" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["x_axis"] == "window_rel_index"
