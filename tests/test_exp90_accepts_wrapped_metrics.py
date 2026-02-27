from __future__ import annotations

import json
from pathlib import Path


def test_exp90_accepts_wrapped_retrieval_metrics(tmp_path: Path) -> None:
    """exp90_plot_fig1 should accept both flat and wrapped retrieval_metrics.json.

    The wrapped format is produced by some eval pipelines:
      {"eval_id": ..., "eval_dir": ..., "payload": {...actual metrics...}}
    """

    # --- prepare a minimal input run_dir ---
    run_dir = tmp_path / "eval__seed0"
    run_dir.mkdir(parents=True)

    ckpt_list = {
        "selected": [
            {"name": "step_000100.pt", "step": 100},
            {"name": "step_000200.pt", "step": 200},
        ]
    }
    (run_dir / "ckpt_list.json").write_text(json.dumps(ckpt_list), encoding="utf-8")

    payload = {
        "layer": "stage4",
        "split": "val",
        "pair_mode": "consecutive",
        "pairs": [
            {
                "a": "step_000100.pt",
                "b": "step_000200.pt",
                "by_k": {
                    "10": {"jaccard": 0.5, "spearman": 0.25},
                    "20": {"jaccard": 0.4, "spearman": 0.2},
                },
            }
        ],
        "pretrain_id": "pretrain_dummy",
        "indices_hash": "hash_dummy",
    }
    wrapped = {
        "kind": "eval",
        "eval_id": "eval_dummy",
        "eval_dir": str(run_dir),
        "payload": payload,
    }
    (run_dir / "retrieval_metrics.json").write_text(json.dumps(wrapped), encoding="utf-8")

    # --- run exp90 ---
    from experiments.exp90_plot_fig1.main import run

    out_root = tmp_path / "out"
    cfg = {
        "output_root": str(out_root),
        "run_name": "fig1_test",
        "append_timestamp": False,
        "input_run_dirs": [str(run_dir)],
        "plot": {"metric": "both", "ks": [10, 20], "show_seeds": False, "dpi": 72},
        "write_done_file": True,
    }
    run(cfg)

    figs_dir = out_root / "exp90_plot_fig1" / "fig1_test" / "figs"
    assert (figs_dir / "fig1_jaccard_k10.svg").exists() or (figs_dir / "fig1_jaccard_k10.png").exists()
    assert (figs_dir / "fig1_spearman_k20.svg").exists() or (figs_dir / "fig1_spearman_k20.png").exists()
    # files should be non-empty (vector-first)
    p = (figs_dir / "fig1_jaccard_k10.svg") if (figs_dir / "fig1_jaccard_k10.svg").exists() else (figs_dir / "fig1_jaccard_k10.png")
    assert p.stat().st_size > 0
    p2 = (figs_dir / "fig1_spearman_k20.svg") if (figs_dir / "fig1_spearman_k20.svg").exists() else (figs_dir / "fig1_spearman_k20.png")
    assert p2.stat().st_size > 0
