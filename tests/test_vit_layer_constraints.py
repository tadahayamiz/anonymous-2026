from __future__ import annotations

from pathlib import Path

import pytest
import torch


def test_vit_requires_single_final_layer(tmp_path: Path) -> None:
    """ViT path should fail fast when layers != ['final'].

    This must not require timm (we want the constraint to trigger before import).
    """

    from path_ssl_stability.eval.features import extract_features_multilayer_from_ckpt

    ckpt = tmp_path / "toy_vit.pt"
    payload = {
        "model": {},
        "extra": {"backbone": "vit::vit_small_patch16_224", "vit_name": "vit_small_patch16_224"},
    }
    torch.save(payload, ckpt)

    loaders = {"train": [(torch.zeros(1, 3, 96, 96), torch.zeros(1, dtype=torch.long))]}

    with pytest.raises(ValueError):
        extract_features_multilayer_from_ckpt(
            ckpt_path=ckpt,
            loaders=loaders,
            device="cpu",
            layers=["final", "stage4"],
            dtype="fp16",
        )
