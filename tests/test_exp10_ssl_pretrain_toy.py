from __future__ import annotations

from pathlib import Path


def _base_cfg(tmp_path: Path):
    return {
        "seed": 0,
        "num_threads": 1,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp10_ssl_pretrain",
        "run_name": "toy",
        "append_timestamp": False,
        "dataset": {"kind": "toy", "data_root": "."},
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
    }


def test_exp10_bt_resnet_toy_smoke(tmp_path: Path) -> None:
    from experiments.exp10_ssl_pretrain.main import run

    cfg = _base_cfg(tmp_path)
    cfg["ssl"] = {"method": "bt", "lambda_offdiag": 0.005}
    cfg["run_name"] = "bt_resnet"

    run(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    assert (out_dir / "DONE").exists()
    assert (out_dir / "ckpts" / "last.pt").exists()


def test_exp10_simsiam_resnet_toy_smoke(tmp_path: Path) -> None:
    from experiments.exp10_ssl_pretrain.main import run

    cfg = _base_cfg(tmp_path)
    cfg["ssl"] = {"method": "simsiam"}
    cfg["run_name"] = "simsiam_resnet"

    run(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    assert (out_dir / "DONE").exists()
    assert (out_dir / "ckpts" / "last.pt").exists()


def test_exp10_dino_resnet_toy_smoke(tmp_path: Path) -> None:
    from experiments.exp10_ssl_pretrain.main import run

    cfg = _base_cfg(tmp_path)
    cfg["ssl"] = {
        "method": "dino",
        "out_dim": 128,
        "teacher_temp": 0.04,
        "student_temp": 0.1,
        "center_momentum": 0.9,
        "ema_momentum": 0.9,
    }
    cfg["run_name"] = "dino_resnet"

    run(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    assert (out_dir / "DONE").exists()
    assert (out_dir / "ckpts" / "last.pt").exists()


def test_exp10_checkpoint_sampling_writes_step_ckpts(tmp_path: Path) -> None:
    """Ensure exp10 can write multiple step checkpoints (needed for plateau/instability analyses)."""
    from experiments.exp10_ssl_pretrain.main import run

    cfg = _base_cfg(tmp_path)
    cfg["ssl"] = {"method": "bt", "lambda_offdiag": 0.005}
    cfg["run_name"] = "bt_resnet_ckpt_sampling"
    # Make training deterministic and short: 2 steps total.
    cfg["regime"] = {"n_samples": 16}
    cfg["train"]["batch_size"] = 8
    cfg["train"]["epochs"] = 1
    # Save from the beginning and write every step.
    cfg["checkpoint_sampling"] = {
        "late_phase_ratio": 1.0,
        "every_n_steps": 1,
        "max_ckpts": 4,
        "rolling_keep_last": True,
        "stop_when_buffer_full": False,
    }

    run(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"]
    ckpt_dir = out_dir / "ckpts"
    step_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    assert len(step_ckpts) >= 1
