from __future__ import annotations

import json
from pathlib import Path


def test_exp10_plateau_json_writes_post_ckpts(tmp_path: Path) -> None:
    """Regression test: plateau.json must include post_ckpts when EMA-plateau window sampling is used."""
    from experiments.exp10_ssl_pretrain.main import run

    cfg = {
        "seed": 0,
        "num_threads": 1,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp10_ssl_pretrain",
        "run_name": "toy_plateau_post",
        "append_timestamp": False,
        "dataset": {"kind": "toy", "data_root": "."},
        "regime": {"n_samples": 160},  # 20 steps with batch_size=8
        "train": {
            "img_size": 96,
            "batch_size": 8,
            "num_workers": 0,
            "epochs": 1,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "amp": False,
        },
        "checkpoint": {"save_last": True},
        "write_done_file": True,
        "model": {
            "backbone": "resnet18",
            "imagenet_pretrained": False,
            "proj_hidden_dim": 64,
            "proj_out_dim": 64,
            "pred_hidden_dim": 32,
        },
        "ssl": {"method": "bt", "lambda_offdiag": 0.005},
        "checkpoint_sampling": {
            "late_phase_ratio": 0.0,
            "every_n_steps": 1,
            "max_ckpts": 6,  # pre=3, post=3 by default
            "rolling_keep_last": True,
            "stop_when_buffer_full": False,
            "early_stop": {
                "enabled": True,
                "mode": "ema_plateau",
                "ema_alpha": 0.1,
                "improve_window_steps": 3,
                # Large threshold -> plateau triggers quickly in this tiny toy run.
                "min_rel_improve": 10.0,
                "patience_windows": 1,
                "warmup_steps": 3,
                "require_pre_buffer_full": False,
            },
        },
        "tqdm_disable": True,
    }

    run(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    plateau_path = out_dir / "plateau.json"
    assert plateau_path.exists()

    d = json.loads(plateau_path.read_text(encoding="utf-8"))
    assert isinstance(d.get("post_ckpts"), list)
    assert len(d["post_ckpts"]) > 0

    ckpt_dir = out_dir / "ckpts"
    for name in d["post_ckpts"]:
        assert (ckpt_dir / name).exists()
