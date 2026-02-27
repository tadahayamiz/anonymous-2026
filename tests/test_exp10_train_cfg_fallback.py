from __future__ import annotations


def test_exp10_train_cfg_fallback_matches_exp10_style() -> None:
    """exp10 should accept exp10-style top-level training keys to avoid silent mismatches."""
    from experiments.exp10_ssl_pretrain.main import _train_get

    # Prefer explicit train.* when present
    cfg = {"amp": False, "lr": 0.9, "epochs": 99, "train": {"amp": True, "lr": 0.1, "epochs": 3}}
    tr = cfg["train"]
    assert _train_get(tr, cfg, "amp", True) is True
    assert _train_get(tr, cfg, "lr", 1e-3) == 0.1
    assert _train_get(tr, cfg, "epochs", 1) == 3

    # Fall back to top-level keys when train.* is missing
    cfg2 = {"amp": False, "lr": 0.9, "epochs": 7, "train": {}}
    tr2 = cfg2["train"]
    assert _train_get(tr2, cfg2, "amp", True) is False
    assert _train_get(tr2, cfg2, "lr", 1e-3) == 0.9
    assert _train_get(tr2, cfg2, "epochs", 1) == 7
