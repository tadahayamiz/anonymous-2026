# -*- coding: utf-8 -*-
"""Augmentation policy resolution.

This module is intentionally torchvision-free so it can be unit-tested in
lightweight environments.

The key goal is to keep experiment defaults consistent across legacy (exp10)
and builder-based (exp12) pretraining implementations.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple


# Paper-canonical BT defaults used in this repo.
BT_CANONICAL_COLOR_JITTER = 0.5
BT_CANONICAL_GAUSSIAN_BLUR = True


def resolve_aug_name(cfg: Dict[str, Any], *, method: str) -> str:
    """Resolve augmentation preset name from cfg.

    cfg["aug"] can be:
      - "auto" | "bt" | "weak" | "strong"
      - dict with at least {"name": ...}

    Policy:
      - auto: bt for BT, strong for others
    """
    aug_cfg = cfg.get("aug", "auto")
    if isinstance(aug_cfg, dict):
        name = str(aug_cfg.get("name", "auto")).lower()
    else:
        name = str(aug_cfg).lower()

    if name == "auto":
        return "bt" if str(method).lower() == "bt" else "strong"
    return name


def resolve_bt_params(cfg: Dict[str, Any]) -> Tuple[float, bool]:
    """Resolve BT-specific augmentation parameters.

    Uses repository-canonical defaults unless explicitly overridden.
    """
    aug_cfg = cfg.get("aug", {})
    cj = BT_CANONICAL_COLOR_JITTER
    gb = BT_CANONICAL_GAUSSIAN_BLUR
    if isinstance(aug_cfg, dict):
        cj = float(aug_cfg.get("color_jitter_strength", cj))
        gb = bool(aug_cfg.get("gaussian_blur", gb))
    return cj, gb
