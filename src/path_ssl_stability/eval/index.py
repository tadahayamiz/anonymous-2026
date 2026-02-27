# src/path_ssl_stability/index.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..artifacts import ArtifactStore
from ..ids import make_index_id, stable_hash_id
from .retrieval import topk_indices_cosine


@dataclass(frozen=True)
class IndexRef:
    index_id: str
    knn_path: Path
    manifest_path: Path


class IndexStore:
    """Artifact-backed kNN index store.

    We currently store explicit top-k neighbor indices (numpy int64 array).
    This is sufficient for stability metrics (Jaccard/Spearman) and avoids
    pulling in heavy ANN dependencies.
    """

    def __init__(self, store: ArtifactStore):
        self.store = store

    def index_dir(self, index_id: str) -> Path:
        return self.store.index_dir(index_id)

    def knn_path(self, index_id: str) -> Path:
        return self.index_dir(index_id) / "knn.npy"

    def manifest_path(self, index_id: str) -> Path:
        return self.index_dir(index_id) / "manifest.json"

    def exists(self, index_id: str) -> bool:
        return self.knn_path(index_id).exists() and self.manifest_path(index_id).exists()

    def load_knn(self, index_id: str) -> np.ndarray:
        p = self.knn_path(index_id)
        if not p.exists():
            raise FileNotFoundError(f"kNN not found: {p}")
        return np.load(str(p))

    def load_manifest(self, index_id: str) -> Dict[str, Any]:
        p = self.manifest_path(index_id)
        if not p.exists():
            raise FileNotFoundError(f"index manifest not found: {p}")
        return json.loads(p.read_text())

    def write(self, *, index_id: str, knn: np.ndarray, manifest: Dict[str, Any]) -> IndexRef:
        d = self.index_dir(index_id)
        d.mkdir(parents=True, exist_ok=True)

        kp = self.knn_path(index_id)
        mp = self.manifest_path(index_id)

        np.save(str(kp), knn.astype(np.int64, copy=False))
        mp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        return IndexRef(index_id=index_id, knn_path=kp, manifest_path=mp)


def ensure_knn_index(
    *,
    artifact_store: ArtifactStore,
    feat_id: str,
    X: np.ndarray,
    k: int,
    metric: str = "cosine",
    backend: str = "bruteforce",
    extra: Optional[Dict[str, Any]] = None,
    cache_policy: str = "use",  # "use" | "refresh"
    manifest: Optional[Dict[str, Any]] = None,
) -> IndexRef:
    """Ensure top-k neighbor indices are computed and stored under artifacts.

    Parameters
    ----------
    feat_id:
        Parent feature artifact id.
    X:
        Embeddings array (N, D). Must be aligned to the same sample order
        used for stability evaluation.
    k:
        Number of neighbors.
    metric/backend:
        Currently supports cosine+bruteforce only.
    manifest:
        Optional extra manifest dict; will be merged into the stored manifest.
    """
    metric = str(metric).lower()
    backend = str(backend).lower()
    if metric != "cosine":
        raise ValueError(f"Only metric='cosine' is supported for now, got {metric}")
    if backend != "bruteforce":
        raise ValueError(f"Only backend='bruteforce' is supported for now, got {backend}")

    index_id = make_index_id(feat_id=feat_id, backend=backend, metric=metric, k=int(k), extra=extra)
    st = IndexStore(artifact_store)

    if cache_policy == "use" and st.exists(index_id):
        # Ensure manifest exists (best-effort). Do not overwrite.
        if manifest is not None and not st.manifest_path(index_id).exists():
            base = {
                "kind": "knn_index",
                "index_id": index_id,
                "feat_id": feat_id,
                "backend": backend,
                "metric": metric,
                "k": int(k),
                "extra": extra or {},
            }
            base.update(manifest)
            st.manifest_path(index_id).write_text(json.dumps(base, indent=2, sort_keys=True))
        return IndexRef(index_id=index_id, knn_path=st.knn_path(index_id), manifest_path=st.manifest_path(index_id))

    # Compute kNN
    knn = topk_indices_cosine(X, k=int(k))
    knn_hash = stable_hash_id({"feat_id": feat_id, "k": int(k), "knn": knn.tolist()[:1]}, prefix="knn")
    # NOTE: We avoid hashing the whole knn matrix here for cost; this hash is only a cheap guard.

    base_manifest: Dict[str, Any] = {
        "kind": "knn_index",
        "index_id": index_id,
        "feat_id": feat_id,
        "backend": backend,
        "metric": metric,
        "k": int(k),
        "extra": extra or {},
        "knn_guard_hash": knn_hash,
        "n": int(knn.shape[0]),
    }
    if manifest:
        base_manifest.update(manifest)

    return st.write(index_id=index_id, knn=knn, manifest=base_manifest)
