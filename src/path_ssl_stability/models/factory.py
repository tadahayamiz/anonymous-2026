# -*- coding: utf-8 -*-
"""Model/Loss factory for SSL pretraining experiments.

This module is intentionally small and opt-in.
Existing experiments (e.g., exp10 BT-ResNet) do not depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from .models import (
    ResNet18EncoderWithProjector,
    ResNet18EncoderWithProjectorPredictor,
    ViTEncoderWithProjector,
    ResNet18EncoderWithDINOHead,
    ViTEncoderWithDINOHead,
)
from .ssl import BarlowTwinsLoss, SimSiamLoss, DINOLoss


@dataclass
class BuiltSSL:
    method: str
    backbone: str
    model: nn.Module
    loss: nn.Module
    extra: Dict[str, Any]
    teacher: nn.Module | None = None


def build_ssl_components(cfg: Dict[str, Any]) -> BuiltSSL:
    """Build model/loss (and optional teacher) from cfg.

    Expected cfg keys:
      cfg["ssl"]["method"]: bt | simsiam | dino
      cfg["model"]["backbone"]: resnet18 | vit
      cfg["model"]["vit_name"] (optional)
      cfg["model"]["imagenet_pretrained"] (bool, optional)
    """

    ssl_cfg = cfg.get("ssl", {}) or {}
    model_cfg = cfg.get("model", {}) or {}

    method = str(ssl_cfg.get("method", "bt")).lower()
    backbone = str(model_cfg.get("backbone", "resnet18")).lower()
    imagenet_pretrained = bool(model_cfg.get("imagenet_pretrained", False))
    vit_name = str(model_cfg.get("vit_name", "vit_small_patch16_224"))

    extra: Dict[str, Any] = {
        "ssl_method": method,
        "backbone": backbone,
    }
    if backbone.startswith("vit") or backbone == "vit":
        extra["backbone"] = f"vit::{vit_name}"
        extra["vit_name"] = vit_name

    # --- BT ---
    if method == "bt":
        if backbone in ("resnet", "resnet18"):
            model = ResNet18EncoderWithProjector(
                proj_hidden_dim=int(model_cfg.get("proj_hidden_dim", 2048)),
                proj_out_dim=int(model_cfg.get("proj_out_dim", 2048)),
            )
        elif backbone in ("vit", "vit_small", "vit_base") or backbone.startswith("vit"):
            model = ViTEncoderWithProjector(
                vit_name=vit_name,
                imagenet_pretrained=imagenet_pretrained,
                proj_hidden_dim=int(model_cfg.get("proj_hidden_dim", 2048)),
                proj_out_dim=int(model_cfg.get("proj_out_dim", 2048)),
            )
        else:
            raise ValueError(f"Unknown backbone for bt: {backbone}")

        loss = BarlowTwinsLoss(lambda_offdiag=float(ssl_cfg.get("lambda_offdiag", 0.005)))
        return BuiltSSL(method=method, backbone=backbone, model=model, loss=loss, extra=extra)

    # --- SimSiam ---
    if method == "simsiam":
        if backbone not in ("resnet", "resnet18"):
            raise ValueError("SimSiam is implemented only for ResNet18 in this repo")
        model = ResNet18EncoderWithProjectorPredictor(
            proj_hidden_dim=int(model_cfg.get("proj_hidden_dim", 2048)),
            proj_out_dim=int(model_cfg.get("proj_out_dim", 2048)),
            pred_hidden_dim=int(model_cfg.get("pred_hidden_dim", 512)),
        )
        loss = SimSiamLoss()
        return BuiltSSL(method=method, backbone=backbone, model=model, loss=loss, extra=extra)

    # --- DINO ---
    if method == "dino":
        out_dim = int(ssl_cfg.get("out_dim", 65536))
        head_hidden_dim = int(ssl_cfg.get("head_hidden_dim", 2048))
        head_nlayers = int(ssl_cfg.get("head_nlayers", 3))

        if backbone in ("resnet", "resnet18"):
            student = ResNet18EncoderWithDINOHead(
                out_dim=out_dim,
                imagenet_pretrained=imagenet_pretrained,
                head_hidden_dim=head_hidden_dim,
                head_nlayers=head_nlayers,
            )
        elif backbone in ("vit", "vit_small", "vit_base") or backbone.startswith("vit"):
            student = ViTEncoderWithDINOHead(
                vit_name=vit_name,
                out_dim=out_dim,
                imagenet_pretrained=imagenet_pretrained,
                head_hidden_dim=head_hidden_dim,
                head_nlayers=head_nlayers,
            )
        else:
            raise ValueError(f"Unknown backbone for dino: {backbone}")

        # Teacher starts as a frozen copy of the student.
        import copy
        teacher = copy.deepcopy(student)
        for p in teacher.parameters():
            p.requires_grad_(False)

        loss = DINOLoss(
            out_dim=out_dim,
            teacher_temp=float(ssl_cfg.get("teacher_temp", 0.04)),
            student_temp=float(ssl_cfg.get("student_temp", 0.1)),
            center_momentum=float(ssl_cfg.get("center_momentum", 0.9)),
        )
        extra.update({"dino_out_dim": out_dim})
        return BuiltSSL(method=method, backbone=backbone, model=student, teacher=teacher, loss=loss, extra=extra)

    raise ValueError(f"Unknown ssl.method: {method}")


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    """EMA update for teacher parameters."""
    m = float(momentum)
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.data.mul_(m).add_(ps.data * (1.0 - m))
