from __future__ import annotations

from pathlib import Path

import pytest


def _cfg(root: Path, exp_name: str, run_name: str, ckpt_dir: str | None = None):
    p = {"root": str(root), "exp_name": exp_name, "run_name": run_name}
    if ckpt_dir is not None:
        p["ckpt_dir"] = ckpt_dir
    return {"pretrain": p}


def test_exp20_rejects_exp12_exp_name(tmp_path: Path) -> None:
    from experiments.exp20_retrieval_eval.main import _resolve_pretrain_ckpt_dir

    with pytest.raises(ValueError):
        _resolve_pretrain_ckpt_dir(_cfg(tmp_path, "exp12_ssl_pretrain", "run"))


def test_exp20_accepts_ckpts_or_checkpoints(tmp_path: Path) -> None:
    from experiments.exp20_retrieval_eval.main import _resolve_pretrain_ckpt_dir

    # ckpts
    run_dir = tmp_path / "exp10_ssl_pretrain" / "r1" / "ckpts"
    run_dir.mkdir(parents=True)
    _, ckpt_dir, _ = _resolve_pretrain_ckpt_dir(_cfg(tmp_path, "exp10_ssl_pretrain", "r1"))
    assert ckpt_dir == run_dir

    # checkpoints
    run_dir2 = tmp_path / "exp10_ssl_pretrain" / "r2" / "checkpoints"
    run_dir2.mkdir(parents=True)
    _, ckpt_dir2, _ = _resolve_pretrain_ckpt_dir(_cfg(tmp_path, "exp10_ssl_pretrain", "r2"))
    assert ckpt_dir2 == run_dir2


def test_exp20_ckpt_dir_override_must_be_under_run_dir(tmp_path: Path) -> None:
    from experiments.exp20_retrieval_eval.main import _resolve_pretrain_ckpt_dir

    (tmp_path / "exp10_ssl_pretrain" / "r3" / "ckpts").mkdir(parents=True)
    bad = tmp_path / "somewhere_else" / "ckpts"
    bad.mkdir(parents=True)
    with pytest.raises(ValueError):
        _resolve_pretrain_ckpt_dir(_cfg(tmp_path, "exp10_ssl_pretrain", "r3", ckpt_dir=str(bad)))
