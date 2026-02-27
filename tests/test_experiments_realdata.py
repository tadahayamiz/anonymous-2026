from __future__ import annotations

from pathlib import Path

import pytest


def test_exp92_plot_fig3_realdata(
    tmp_path: Path,
    real_artifacts_root: str | None,
    real_exp92_params: dict | None,
) -> None:
    """Optional real-data smoke test for exp92_plot_fig3.

    This is SKIPPED unless the user passes:
      --real-artifacts-root <...>
      --real-exp92-pcam-h5-dir <...>
      --real-exp92-eval-id <...>

    It validates that the plot-only pipeline can read exemplars.json and
    split indices, then render a figure grid from the real PCam HDF5.
    """

    if real_artifacts_root is None or real_exp92_params is None:
        pytest.skip("real-data flags not provided")

    from experiments.exp92_plot_fig3.main import run as run_plot

    cfg = {
        "seed": 0,
        "output_root": str(tmp_path / "results"),
        "exp_name": "exp92_plot_fig3",
        "run_name": "real_smoke",
        "append_timestamp": False,
        "artifacts_root": real_artifacts_root,
        "eval_id": real_exp92_params["eval_id"],
        "paths": {"pcam_h5_dir": real_exp92_params["pcam_h5_dir"]},
        "write_done_file": True,
    }

    run_plot(cfg)

    out_dir = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"] / "fig3"
    assert out_dir.exists()
    assert any(p.suffix == ".png" for p in out_dir.glob("*.png"))


def test_exp20_retrieval_eval_realdata(
    tmp_path: Path,
    real_exp20_config: str | None,
) -> None:
    """Optional real-data smoke test for exp20_retrieval_eval.

    This is SKIPPED unless the user passes:
      --real-exp20-config <path/to/config.yaml>

    The config should be a working exp20 config for your environment.
    """

    if real_exp20_config is None:
        pytest.skip("--real-exp20-config not provided")

    import yaml
    from experiments.exp20_retrieval_eval.main import run as run_eval

    cfg = yaml.safe_load(Path(real_exp20_config).read_text(encoding="utf-8"))
    if cfg is None:
        cfg = {}

    # Force output_root into tmp to avoid polluting the repo
    cfg["output_root"] = str(tmp_path / "results")
    cfg.setdefault("exp_name", "exp20_retrieval_eval")
    cfg.setdefault("run_name", "real_smoke")
    cfg.setdefault("append_timestamp", False)

    run_eval(cfg)


def test_exp31_rep_stage_embeddings_realdata(
    tmp_path: Path,
    real_exp31_config: str | None,
) -> None:
    """Optional real-data smoke test for exp31_rep_stage_embeddings.

    This is SKIPPED unless the user passes:
      --real-exp31-config <path/to/config.yaml>

    The config should be a working exp31 config for your environment.
    This test only checks that the experiment runs end-to-end and writes DONE.
    """

    if real_exp31_config is None:
        pytest.skip("--real-exp31-config not provided")

    import yaml
    from experiments.exp31_rep_stage_embeddings.main import run as run_rep

    cfg = yaml.safe_load(Path(real_exp31_config).read_text(encoding="utf-8"))
    if cfg is None:
        cfg = {}

    cfg["output_root"] = str(tmp_path / "results")
    cfg.setdefault("exp_name", "exp31_rep_stage_embeddings")
    cfg.setdefault("run_name", "real_smoke")
    cfg.setdefault("append_timestamp", False)
    cfg.setdefault("write_done_file", True)

    run_rep(cfg)

    done = Path(cfg["output_root"]) / cfg["exp_name"] / cfg["run_name"] / "DONE"
    assert done.exists()


def test_exp10_center_pretrain_realdata(
    tmp_path: Path,
    real_exp10_config: str | None,
) -> None:
    """Optional real-data smoke test for exp10_center_pretrain.

    This is SKIPPED unless the user passes:
      --real-exp10-config <path/to/config.yaml>

    The config should be a *short* / smoke-friendly exp10 config for your environment
    (e.g., tiny subset, few steps, CPU OK). This test checks DONE.
    """

    if real_exp10_config is None:
        pytest.skip("--real-exp10-config not provided")

    import yaml
    from experiments.exp10_center_pretrain.main import run as run_pretrain

    cfg = yaml.safe_load(Path(real_exp10_config).read_text(encoding="utf-8"))
    if cfg is None:
        cfg = {}

    cfg["output_root"] = str(tmp_path / "results")
    cfg.setdefault("exp_name", "exp10_center_pretrain")
    cfg.setdefault("append_timestamp", False)
    cfg.setdefault("write_done_file", True)

    run_pretrain(cfg)

    # run_name is computed inside exp10; locate the latest run dir and confirm DONE
    exp_root = Path(cfg["output_root"]) / cfg["exp_name"]
    assert exp_root.exists()
    run_dirs = sorted([p for p in exp_root.iterdir() if p.is_dir()])
    assert len(run_dirs) > 0
    assert (run_dirs[-1] / "DONE").exists()


def test_exp11_simsiam_pretrain_realdata(
    tmp_path: Path,
    real_exp11_config: str | None,
) -> None:
    """Optional real-data smoke test for exp11_simsiam_pretrain.

    This is SKIPPED unless the user passes:
      --real-exp11-config <path/to/config.yaml>

    The config should be a *short* / smoke-friendly exp11 config for your environment.
    This test checks DONE.
    """

    if real_exp11_config is None:
        pytest.skip("--real-exp11-config not provided")

    import yaml
    from experiments.exp11_simsiam_pretrain.main import run as run_pretrain

    cfg = yaml.safe_load(Path(real_exp11_config).read_text(encoding="utf-8"))
    if cfg is None:
        cfg = {}

    cfg["output_root"] = str(tmp_path / "results")
    cfg.setdefault("exp_name", "exp11_simsiam_pretrain")
    cfg.setdefault("append_timestamp", False)
    cfg.setdefault("write_done_file", True)

    run_pretrain(cfg)

    exp_root = Path(cfg["output_root"]) / cfg["exp_name"]
    assert exp_root.exists()
    run_dirs = sorted([p for p in exp_root.iterdir() if p.is_dir()])
    assert len(run_dirs) > 0
    assert (run_dirs[-1] / "DONE").exists()
