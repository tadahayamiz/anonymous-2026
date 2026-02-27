from __future__ import annotations

from pathlib import Path


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def test_no_ddp_or_syncbn_in_exp10_entrypoint() -> None:
    """Confirm exp10 pretrain entrypoint does not silently enable DDP/SyncBN.

    The user's comparisons assume single-process training. If DDP/SyncBN were
    enabled implicitly, it could change optimization dynamics.
    """
    t = _read("experiments/exp10_ssl_pretrain/main.py")
    banned = [
        "DistributedDataParallel",
        "torch.distributed",
        "init_process_group",
        "SyncBatchNorm",
        "convert_sync_batchnorm",
    ]
    for token in banned:
        assert token not in t, f"exp10 contains unexpected token: {token}"


def test_amp_key_present_in_exp10_configs() -> None:
    """Sanity: exp10 configs expose AMP control (top-level or train.*)."""
    c = _read("experiments/exp10_ssl_pretrain/config.yaml")
    assert "amp:" in c
