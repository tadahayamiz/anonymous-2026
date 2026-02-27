# -*- coding: utf-8 -*-
# src/path_ssl_stability/models.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# torchvision is optional in lightweight envs.
try:  # pragma: no cover
    import torchvision.models as tvm  # type: ignore
except Exception:  # pragma: no cover
    tvm = None  # type: ignore


class _FallbackConvEncoder(nn.Module):
    """Small ConvNet used when torchvision is unavailable/broken.

    This is NOT intended to match ResNet18 performance; it's only for toy tests.
    Output feature dim: 512.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _require_timm() -> None:
    try:
        import timm  # noqa: F401
    except Exception as e:
        raise ImportError("ViT/DINO backbones require timm. Please `pip install timm`.") from e

class MLPProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResNet18EncoderWithProjector(nn.Module):
    def __init__(self, proj_hidden_dim: int = 2048, proj_out_dim: int = 2048):
        super().__init__()
        if tvm is None:
            base = None
            self.encoder = _FallbackConvEncoder()
        else:
            base = tvm.resnet18(weights=None)
            self.encoder = nn.Sequential(*list(base.children())[:-1])  # (B,512,1,1)
        self.feat_dim = 512
        self.projector = MLPProjector(self.feat_dim, proj_hidden_dim, proj_out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(1)
        z = self.projector(h)
        return h, z


# --- SimSiam model wrapper ---
# NOTE: assumes you already have ResNet18EncoderWithProjector implemented as:
#   self.encoder  (ResNet18 trunk -> (B,512,1,1) pooled -> (B,512))
#   self.projector (MLP -> z)
# and forward returns (h, z)

class ResNet18EncoderWithProjectorPredictor(nn.Module):
    """
    SimSiam: encoder + projector + predictor.
    Forward returns: (h, z, p)
    """
    def __init__(
        self,
        proj_hidden_dim: int = 2048,
        proj_out_dim: int = 2048,
        pred_hidden_dim: int = 512,
    ):
        super().__init__()
        base = ResNet18EncoderWithProjector(
            proj_hidden_dim=proj_hidden_dim,
            proj_out_dim=proj_out_dim,
        )
        self.encoder = base.encoder
        self.projector = base.projector

        self.predictor = nn.Sequential(
            nn.Linear(proj_out_dim, pred_hidden_dim, bias=False),
            nn.BatchNorm1d(pred_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(pred_hidden_dim, proj_out_dim, bias=True),
        )

    def forward(self, x: torch.Tensor):
        # mimic your BT forward signature + add predictor
        h = self.encoder(x)               # (B, 512, 1, 1) or already pooled depending on your base
        if h.dim() == 4:
            h = F.adaptive_avg_pool2d(h, (1, 1)).flatten(1)
        z = self.projector(h)
        p = self.predictor(z)
        return h, z, p


# --- ViT backbone wrappers (optional; requires timm) ---
class ViTEncoderWithProjector(nn.Module):
    """ViT encoder + projector for BT-like objectives.

    This keeps the same forward signature as ResNet18EncoderWithProjector:
      forward(x) -> (h, z)

    Notes:
      - ViT feature extraction in this repo supports only layer='final'.
      - For training, this wrapper uses timm.create_model(vit_name, num_classes=0).
    """

    def __init__(
        self,
        vit_name: str = "vit_small_patch16_224",
        imagenet_pretrained: bool = False,
        proj_hidden_dim: int = 2048,
        proj_out_dim: int = 2048,
    ):
        super().__init__()
        _require_timm()
        import timm  # type: ignore

        self.vit_name = str(vit_name)
        self.backbone = timm.create_model(self.vit_name, pretrained=bool(imagenet_pretrained), num_classes=0)
        # timm models expose num_features
        self.feat_dim = int(getattr(self.backbone, "num_features", 0) or 0)
        if self.feat_dim <= 0:
            raise RuntimeError(f"Failed to infer ViT feature dim for: {self.vit_name}")
        self.projector = MLPProjector(self.feat_dim, proj_hidden_dim, proj_out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Prefer forward_features() for stable feature extraction
        feats = self.backbone.forward_features(x)
        if feats.dim() == 3:
            h = feats[:, 0, :]  # CLS
        elif feats.dim() == 2:
            h = feats
        else:
            raise RuntimeError(f"Unexpected ViT forward_features shape: {tuple(feats.shape)}")
        z = self.projector(h)
        return h, z


class DINOHead(nn.Module):
    """Simple DINO head: MLP + output projection."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 2048,
        nlayers: int = 3,
    ):
        super().__init__()
        layers = []
        d = in_dim
        for i in range(max(1, int(nlayers) - 1)):
            layers += [
                nn.Linear(d, hidden_dim, bias=False),
                nn.GELU(),
            ]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim, bias=True))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ResNet18EncoderWithDINOHead(nn.Module):
    """ResNet18 encoder + DINO head.

    forward(x) -> (h, logits)
    """

    def __init__(
        self,
        out_dim: int = 65536,
        imagenet_pretrained: bool = False,
        head_hidden_dim: int = 2048,
        head_nlayers: int = 3,
    ):
        super().__init__()
        if tvm is None:
            # fallback for toy tests
            self.encoder = _FallbackConvEncoder()
        else:
            try:
                from torchvision.models import resnet18
                try:
                    from torchvision.models import ResNet18_Weights
                    weights = ResNet18_Weights.IMAGENET1K_V1 if imagenet_pretrained else None
                    base = resnet18(weights=weights)
                except Exception:
                    base = resnet18(pretrained=bool(imagenet_pretrained))
            except Exception as e:
                raise ImportError("ResNet18 backbone requires torchvision") from e

            self.encoder = nn.Sequential(*list(base.children())[:-1])
        self.feat_dim = 512
        self.head = DINOHead(self.feat_dim, int(out_dim), hidden_dim=int(head_hidden_dim), nlayers=int(head_nlayers))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        if h.dim() == 4:
            h = h.flatten(1)
        logits = self.head(h)
        return h, logits


class ViTEncoderWithDINOHead(nn.Module):
    """ViT encoder + DINO head (requires timm)."""

    def __init__(
        self,
        vit_name: str = "vit_small_patch16_224",
        out_dim: int = 65536,
        imagenet_pretrained: bool = False,
        head_hidden_dim: int = 2048,
        head_nlayers: int = 3,
    ):
        super().__init__()
        _require_timm()
        import timm  # type: ignore

        self.vit_name = str(vit_name)
        self.backbone = timm.create_model(self.vit_name, pretrained=bool(imagenet_pretrained), num_classes=0)
        self.feat_dim = int(getattr(self.backbone, "num_features", 0) or 0)
        if self.feat_dim <= 0:
            raise RuntimeError(f"Failed to infer ViT feature dim for: {self.vit_name}")
        self.head = DINOHead(self.feat_dim, int(out_dim), hidden_dim=int(head_hidden_dim), nlayers=int(head_nlayers))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone.forward_features(x)
        if feats.dim() == 3:
            h = feats[:, 0, :]
        elif feats.dim() == 2:
            h = feats
        else:
            raise RuntimeError(f"Unexpected ViT forward_features shape: {tuple(feats.shape)}")
        logits = self.head(h)
        return h, logits
