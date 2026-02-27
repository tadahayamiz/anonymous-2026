# -*- coding: utf-8 -*-
# src/path_ssl_stability/artifacts.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from ..utils import ensure_dir, save_json


@dataclass(frozen=True)
class ArtifactStore:
    """Resolve and persist artifact paths under a single root.

    This is intentionally *thin*.
    Experiments should NOT invent their own directory conventions.

    Layout (recommended):

      artifacts/
        datasets/{dataset_id}/splits/{split_id}/...
        pretrain/{pretrain_id}/...   (optional, if you choose to mirror ckpts)
        features/{feat_id}/{split}.pt
        index/{index_id}/...
        eval/{eval_id}/...

    Note: We don't force you to move existing ckpts today.
    You can keep ckpts under results/exp01/... and still store derived artifacts here.
    """

    root_dir: str

    def root(self) -> Path:
        return Path(ensure_dir(self.root_dir))

    # -----------------
    # datasets / splits
    # -----------------
    def dataset_dir(self, dataset_id: str) -> Path:
        return self.root() / "datasets" / dataset_id

    def split_dir(self, dataset_id: str, split_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "splits" / split_id

    def indices_dir(self, dataset_id: str, split_id: str) -> Path:
        return self.split_dir(dataset_id, split_id) / "indices"

    # ---------
    # features
    # ---------
    def feat_dir(self, feat_id: str) -> Path:
        return self.root() / "features" / feat_id

    def feat_path(self, feat_id: str, split: str) -> Path:
        return self.feat_dir(feat_id) / f"{split}.pt"

    # ------
    # index
    # ------
    def index_dir(self, index_id: str) -> Path:
        return self.root() / "index" / index_id

    # -----
    # eval
    # -----
    def eval_dir(self, eval_id: str) -> Path:
        return self.root() / "eval" / eval_id

    # --------
    # analysis
    # --------
    def analysis_dir(self, analysis_id: str) -> Path:
        """Free-form analysis artifacts (tables, intermediate results).

        Use this for results that are not strictly "index" or "eval" but must
        be reproducible and cacheable (e.g., Fig2 CKA/ED tables).
        """
        return self.root() / "analysis" / analysis_id

    # --------
    # figures
    # --------
    def figures_dir(self) -> Path:
        return self.root() / "figures"

    # ---------
    # manifests
    # ---------
    def write_manifest(self, path: Path, obj: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(obj, path)

    def write_manifest_if_absent(self, path: Path, obj: Dict[str, Any]) -> None:
        if path.exists():
            return
        self.write_manifest(path, obj)


def maybe_store_from_cfg(cfg: Dict[str, Any]) -> ArtifactStore:
    """Small helper to standardize config key."""
    root = str(cfg.get("artifacts_root", cfg.get("cache_root", "artifacts")))
    return ArtifactStore(root_dir=root)
