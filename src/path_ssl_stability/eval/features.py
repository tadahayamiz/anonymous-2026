# -*- coding: utf-8 -*-
# src/path_ssl_stability/features.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

# NOTE: Do not import heavy model deps (torchvision) at module import time.
# Import inside feature extraction functions instead so lightweight utilities
# (e.g., artifact stores, smoke tests) can run without torchvision.
from ..utils import ensure_dir, save_json
from ..artifacts import ArtifactStore


# -----------------------------
# ckpt utils
# -----------------------------
def list_ckpts(ckpt_dir: Path) -> List[Path]:
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in: {ckpt_dir}")
    return ckpts


def infer_step(ckpt_path: Path) -> int:
    stem = ckpt_path.stem
    if stem.startswith("step_"):
        try:
            return int(stem.replace("step_", ""))
        except Exception:
            return -1
    return -1


def resolve_ckpts(ckpt_dir: Path, max_ckpts: int | None = None, start_from_step: int | None = None) -> List[Path]:
    ckpts = list_ckpts(ckpt_dir)
    if start_from_step is not None:
        ckpts = [p for p in ckpts if infer_step(p) >= start_from_step]
    if max_ckpts is not None and len(ckpts) > max_ckpts:
        ckpts = ckpts[-max_ckpts:]
    return ckpts


def select_ckpt_group(
    ckpts: List[Path],
    mode: str,
    *,
    lastK_ratio: float = 0.2,
    lastK_n: int | None = None,
) -> List[Path]:
    if mode == "last":
        return [ckpts[-1]]
    if mode == "all":
        return ckpts
    if mode == "lastK":
        if lastK_n is not None:
            k = max(1, min(len(ckpts), lastK_n))
        else:
            k = max(1, int(round(len(ckpts) * lastK_ratio)))
        return ckpts[-k:]
    raise ValueError(f"Unknown mode: {mode}")


# -----------------------------
# features + cache
# -----------------------------
@dataclass
class FeatureBatch:
    X: torch.Tensor
    y: torch.Tensor


class FeatureCache:
    """
    Cache features per (pretrain_id, ckpt_name, layer, split).

    Path:
      root/pretrain_id/ckpt_name/layer/split.pt
    """
    def __init__(self, root_dir: str):
        self.root = ensure_dir(root_dir)

    def _path(self, pretrain_id: str, ckpt_name: str, layer: str, split: str) -> Path:
        return Path(self.root) / pretrain_id / ckpt_name / layer / f"{split}.pt"

    def get(self, pretrain_id: str, ckpt_name: str, layer: str, split: str) -> Optional[FeatureBatch]:
        p = self._path(pretrain_id, ckpt_name, layer, split)
        if not p.exists():
            return None
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        return FeatureBatch(X=d["X"], y=d["y"])

    def set(self, pretrain_id: str, ckpt_name: str, layer: str, split: str, batch: FeatureBatch) -> None:
        p = self._path(pretrain_id, ckpt_name, layer, split)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"X": batch.X.cpu(), "y": batch.y.cpu()}, str(p))

    def write_manifest(self, pretrain_id: str, manifest: Dict[str, Any]) -> None:
        p = Path(self.root) / pretrain_id / "manifest.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        save_json(manifest, p)


def _xy_from_batch(batch):
    if isinstance(batch, dict):
        if "X" not in batch or "y" not in batch:
            raise KeyError("FeatureBatch dict must have keys 'X' and 'y'.")
        return batch["X"], batch["y"]
    if hasattr(batch, "X") and hasattr(batch, "y"):
        return batch.X, batch.y
    raise TypeError("batch must be dict{'X','y'} or object with attributes X,y")

class ArtifactFeatureStore:
    """Feature store backed by ArtifactStore.

    This is the *recommended* path forward.

    - Key = feat_id (deterministic)
    - Each split is stored at: artifacts/features/{feat_id}/{split}.pt
    - A manifest.json is stored at: artifacts/features/{feat_id}/manifest.json
    """

    def __init__(self, store: ArtifactStore):
        self.store = store

    def get(self, feat_id: str, split: str) -> Optional[FeatureBatch]:
        p = self.store.feat_path(feat_id, split)
        if not p.exists():
            return None
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        return FeatureBatch(X=d["X"], y=d["y"])

    def set(self, feat_id: str, split: str, batch) -> None:
        p = self.store.feat_path(feat_id, split)
        p.parent.mkdir(parents=True, exist_ok=True)

        X, y = _xy_from_batch(batch)
        torch.save({"X": X.detach().cpu(), "y": y.detach().cpu()}, str(p))

    def write_manifest(self, feat_id: str, manifest: Dict[str, Any]) -> None:
        p = self.store.feat_dir(feat_id) / "manifest.json"
        self.store.write_manifest(p, manifest)


def get_features(
    cache: FeatureCache,
    pretrain_id: str,
    ckpt_name: str,
    layer_required: str,
    split: str,
) -> FeatureBatch:
    b = cache.get(pretrain_id, ckpt_name, layer_required, split)
    if b is None:
        raise FileNotFoundError(f"Cache miss: {pretrain_id}/{ckpt_name}/{layer_required}/{split}")
    return b


# -----------------------------
# multi-layer extraction (internal optimization)
# -----------------------------
def _layer_to_seq_index(layer: str) -> int:
    """
    encoder = nn.Sequential(*list(resnet18.children())[:-1])
      0 conv1
      1 bn1
      2 relu
      3 maxpool
      4 layer1
      5 layer2
      6 layer3
      7 layer4
      8 avgpool
    We capture AFTER layer{1..4}, i.e., at indices 4..7.
    """
    table = {
        "stage1": 4,  # after layer1
        "stage2": 5,  # after layer2
        "stage3": 6,  # after layer3
        "stage4": 7,  # after layer4
        # optional: if you ever want "avgpool" explicitly:
        # "avgpool": 8,
    }
    if layer not in table:
        raise ValueError(f"Unknown layer: {layer} (expected one of {list(table.keys())})")
    return table[layer]

# -----------------------------
# ckpt parsing (minimal, safe)
# -----------------------------
def _load_ckpt_payload(ckpt_path: Path) -> Dict[str, Any]:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    # legacy: raw state_dict
    if not isinstance(payload, dict):
        return {"model": payload, "extra": {}}
    # legacy: state_dict-like dict without wrapper
    if "model" not in payload and all(isinstance(k, str) for k in payload.keys()):
        return {"model": payload, "extra": {}}
    payload.setdefault("extra", {})
    return payload


def _get_ckpt_extra(payload: Dict[str, Any]) -> Dict[str, Any]:
    extra = payload.get("extra", {})
    if extra is None or not isinstance(extra, dict):
        return {}
    return extra


@torch.no_grad()
def extract_features_multilayer_from_ckpt(
    ckpt_path: Path,
    loaders: Dict[str, Any],   # DataLoader dict
    device: str,
    layers: Sequence[str],
    dtype: str = "fp16",
) -> Dict[str, Dict[str, FeatureBatch]]:
    """
    Backward-compatible extractor.

    - Default behavior (unchanged): ResNet18 + stage1..4.
    - Optional: ViT final-only extraction when ckpt 'extra.backbone' starts with 'vit'
      AND requested layer is only 'final'.
    """
    payload = _load_ckpt_payload(ckpt_path)
    extra = _get_ckpt_extra(payload)
    backbone = str(extra.get("backbone", "resnet18")).lower()

    layers = list(layers)

    # --- ViT path (opt-in) ---
    if backbone.startswith("vit"):
        # ViT: enforce a single, canonical layer.
        # (Comparisons across intermediate blocks are out-of-scope in this repo.)
        if len(layers) != 1 or layers[0] != "final":
            raise ValueError(f"ViT supports only a single layer=['final'] (requested: {layers})")

        try:
            import timm  # type: ignore
        except Exception as e:
            raise ImportError("ViT feature extraction requires timm. Please `pip install timm`.") from e

        vit_name = str(extra.get("vit_name", "vit_small_patch16_224"))

        # scratch init (timm does NOT imply pretrained)
        vit = timm.create_model(vit_name, pretrained=False, num_classes=0)

        sd_full = payload.get("model", payload)

        # try to load from common prefixes; strict=False keeps it safe
        # Accept: encoder.* / backbone.* / student_backbone.* (DINO wrapper)
        def _sub_sd(prefix: str) -> Dict[str, torch.Tensor]:
            out = {}
            for k, v in sd_full.items():
                if k.startswith(prefix):
                    out[k[len(prefix):]] = v
            return out

        sd_try = (
            _sub_sd("encoder.")
            or _sub_sd("backbone.")
            or _sub_sd("student_backbone.")
            or _sub_sd("module.encoder.")
            or _sub_sd("module.backbone.")
            or _sub_sd("module.student_backbone.")
        )
        if sd_try:
            vit.load_state_dict(sd_try, strict=False)
        else:
            vit.load_state_dict(sd_full, strict=False)

        vit.eval().to(device)

        out: Dict[str, Dict[str, FeatureBatch]] = {"final": {}}

        for split, loader in loaders.items():
            Xs: List[torch.Tensor] = []
            ys: List[torch.Tensor] = []

            for x, y in tqdm(loader, desc=f"extract_vit[{split}] {ckpt_path.name}", leave=False):
                x = x.to(device, non_blocking=True).float()

                feats = vit.forward_features(x)
                if feats.dim() == 3:
                    feats = feats[:, 0, :]  # CLS token
                elif feats.dim() != 2:
                    raise RuntimeError(f"Unexpected ViT forward_features shape: {tuple(feats.shape)}")

                if dtype == "fp16":
                    feats = feats.half()

                Xs.append(feats.detach().cpu())
                ys.append(y.detach().cpu())

            X_all = torch.cat(Xs, dim=0)
            y_all = torch.cat(ys, dim=0).long()
            out["final"][split] = FeatureBatch(X=X_all, y=y_all)

        return out

    # --- ResNet path ---
    wanted_idx = {layer: _layer_to_seq_index(layer) for layer in layers}

    # Retrieval stability uses backbone features.
    # Projector/head are training-only and can vary by SSL method (BT vs SimSiam vs DINO).
    # Loading them here can cause size-mismatch errors, so we load encoder/backbone weights only.

    import torch.nn as nn
    from path_ssl_stability.models.models import _FallbackConvEncoder  # type: ignore
    try:  # pragma: no cover
        import torchvision.models as tvm  # type: ignore
    except Exception:  # pragma: no cover
        tvm = None  # type: ignore

    class _ResNet18EncoderOnly(nn.Module):
        def __init__(self):
            super().__init__()
            if tvm is None:
                self.encoder = _FallbackConvEncoder()
            else:
                base = tvm.resnet18(weights=None)
                self.encoder = nn.Sequential(*list(base.children())[:-1])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.encoder(x)

    sd_full = payload.get("model", payload)

    def _build_encoder_sd(sd_in: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in sd_in.items():
            k2 = k[7:] if k.startswith("module.") else k
            if k2.startswith("encoder."):
                out[k2] = v
            elif k2.startswith("backbone."):
                out["encoder." + k2[len("backbone.") :]] = v
            elif k2.startswith("student_backbone."):
                out["encoder." + k2[len("student_backbone.") :]] = v
        return out

    sd_enc = _build_encoder_sd(sd_full)
    if not sd_enc:
        raise RuntimeError(
            "Could not find encoder/backbone weights in checkpoint state_dict. "
            "Expected keys starting with encoder.* or backbone.*"
        )

    model = _ResNet18EncoderOnly()
    model.load_state_dict(sd_enc, strict=True)
    model.eval().to(device)

    enc = model.encoder
    # If torchvision is unavailable, encoder may be the fallback ConvNet.
    # In that case, use its internal Sequential for stage-like hooks.
    if not isinstance(enc, nn.Sequential) and hasattr(enc, "net") and isinstance(getattr(enc, "net"), nn.Sequential):
        enc = getattr(enc, "net")
        # stage indices for _FallbackConvEncoder.net
        fallback_idx = {"stage1": 2, "stage2": 5, "stage3": 8, "stage4": 11}
        for layer in layers:
            if layer not in fallback_idx:
                raise ValueError(f"Fallback encoder supports only {list(fallback_idx.keys())} (requested: {layers})")
        wanted_idx = {layer: fallback_idx[layer] for layer in layers}

    enc.eval()

    out: Dict[str, Dict[str, FeatureBatch]] = {layer: {} for layer in layers}

    for split, loader in loaders.items():
        Xs = {layer: [] for layer in layers}
        ys = []

        for x, y in tqdm(loader, desc=f"extract[{split}] {ckpt_path.name}", leave=False):
            x = x.to(device, non_blocking=True).float()

            h = x
            for i, m in enumerate(enc):
                h = m(h)
                for layer, idx in wanted_idx.items():
                    if i == idx:
                        pooled = F.adaptive_avg_pool2d(h, output_size=(1, 1)).flatten(1)
                        if dtype == "fp16":
                            pooled = pooled.half()
                        Xs[layer].append(pooled.detach().cpu())

            ys.append(y.detach().cpu())

        y_all = torch.cat(ys, dim=0).long()
        for layer in layers:
            X_all = torch.cat(Xs[layer], dim=0)
            out[layer][split] = FeatureBatch(X=X_all, y=y_all)

    return out


def ensure_features_cached(
    cache: FeatureCache,
    pretrain_id: str,
    ckpt_path: Path,
    loaders: Dict[str, Any],
    device: str,
    *,
    layers_to_cache: Sequence[str],
    dtype: str = "fp16",
    cache_policy: str = "use",   # "use" | "refresh"
) -> None:
    """
    Ensure (pretrain_id, ckpt_name, layer, split) features exist for requested layers.
    - cache_policy="use": only fill missing
    - cache_policy="refresh": recompute and overwrite
    """
    ckpt_name = ckpt_path.name
    layers_to_cache = list(layers_to_cache)

    # determine which layers are missing (any split missing -> consider missing)
    missing_layers: List[str] = []
    for layer in layers_to_cache:
        for split in loaders.keys():
            hit = cache.get(pretrain_id, ckpt_name, layer, split) is not None
            if (cache_policy == "refresh") or (not hit):
                if layer not in missing_layers:
                    missing_layers.append(layer)
                break

    if not missing_layers:
        return

    extracted = extract_features_multilayer_from_ckpt(
        ckpt_path=ckpt_path,
        loaders=loaders,
        device=device,
        layers=missing_layers,  # only compute what we need
        dtype=dtype,
    )

    for layer, by_split in extracted.items():
        for split, batch in by_split.items():
            cache.set(pretrain_id, ckpt_name, layer, split, batch)


def ensure_features_cached_artifact(
    store: ArtifactFeatureStore,
    *,
    feat_id: str,
    ckpt_path: Path,
    loaders: Dict[str, Any],
    device: str,
    layer: str,
    dtype: str = "fp16",
    cache_policy: str = "use",  # "use" | "refresh"
    manifest: Dict[str, Any] | None = None,
) -> None:
    """Ensure artifact-backed features exist for (feat_id, split)."""

    # 1) determine which splits are missing
    missing = []
    for split in loaders.keys():
        hit = store.get(feat_id, split) is not None
        if (cache_policy == "refresh") or (not hit):
            missing.append(split)

    # 2) even if nothing to compute, ensure manifest exists (best practice)
    if not missing:
        if manifest is not None:
            # write only if absent to avoid accidental overwrite
            p = store.store.feat_dir(feat_id) / "manifest.json"
            if not p.exists():
                store.write_manifest(feat_id, manifest)
        return

    # 3) compute missing splits only
    extracted = extract_features_multilayer_from_ckpt(
        ckpt_path=ckpt_path,
        loaders={s: loaders[s] for s in missing},
        device=device,
        layers=[layer],
        dtype=dtype,
    )

    for _layer, by_split in extracted.items():
        for split, batch in by_split.items():
            store.set(feat_id, split, batch)

    # 4) write/refresh manifest after compute
    if manifest is not None:
        store.write_manifest(feat_id, manifest)
