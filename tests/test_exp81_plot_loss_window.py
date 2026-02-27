from __future__ import annotations

import json
from pathlib import Path


def test_exp81_plot_loss_window_toy_smoke(tmp_path: Path) -> None:
    """exp81 smoke test (fast): reads jsonl logs and writes a png."""

    from experiments.exp81_plot_loss_window.main import run as run_plot

    in_root = tmp_path / "pretrain"
    in_root.mkdir(parents=True, exist_ok=True)

    # Two fake pretrain runs with aligned steps
    for rn, bias in (("seed0", 0.0), ("seed1", 0.2)):
        d = in_root / rn
        d.mkdir(parents=True, exist_ok=True)
        log = d / "train_log.jsonl"
        rows = [
            {"step": 0, "loss": 2.0 + bias},
            {"step": 100, "loss": 1.0 + bias},
            {"step": 200, "loss": 0.8 + bias},
        ]
        log.write_text("\n".join([json.dumps(r) for r in rows]) + "\n", encoding="utf-8")

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp81_plot_loss_window",
        "run_name": "toy",
        "append_timestamp": False,
        "input_root": str(in_root),
        "input_runs": ["seed0", "seed1"],
        "plot": {
            "window": {"start_step": 100, "end_step": 200, "shade": True},
            "show_seeds": True,
            "show_mean": True,
            "with_grid": False,
            "dpi": 120,
            "title": "toy",
        },
        "out": {"filename": "loss_window.png"},
        "write_done_file": True,
    }

    run_plot(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"] / "plots"
    out_path = out_dir / "loss_window.png"
    assert out_path.exists(), f"loss plot not created: {out_path}"
    assert (Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"] / "DONE").exists()
