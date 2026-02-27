# src/path_ssl_stability/splits.py

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import torch

from path_ssl_stability.artifacts import ArtifactStore
from path_ssl_stability.ids import stable_hash_id, make_split_id


def _sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def _hash_indices_obj(obj: Any) -> str:
    """
    Compute a stable hash for indices object.
    We serialize with torch.save into bytes (stable enough for our use),
    then sha1.
    """
    import io

    buf = io.BytesIO()
    torch.save(obj, buf)
    return _sha1_bytes(buf.getvalue())


@dataclass(frozen=True)
class SplitRef:
    split_id: str
    indices_path: Path
    manifest_path: Path
    indices_hash: str


class SplitStore:
    """
    Artifact-backed split indices store.
    """

    def __init__(self, store: ArtifactStore):
        self.store = store

    def split_dir(self, split_id: str) -> Path:
        root = getattr(self.store, "root_dir", None)
        if root is None:
            root = getattr(self.store, "root", None)
        if root is None:
            raise AttributeError("ArtifactStore must have 'root_dir' or 'root'.")
        return Path(root) / "splits" / split_id

    def indices_path(self, split_id: str) -> Path:
        return self.split_dir(split_id) / "indices.pt"

    def manifest_path(self, split_id: str) -> Path:
        return self.split_dir(split_id) / "manifest.json"

    def exists(self, split_id: str) -> bool:
        return self.indices_path(split_id).exists() and self.manifest_path(split_id).exists()

    def load_indices(self, split_id: str) -> Any:
        p = self.indices_path(split_id)
        if not p.exists():
            raise FileNotFoundError(f"split indices not found: {p}")
        return torch.load(str(p), map_location="cpu", weights_only=False)

    def load_manifest(self, split_id: str) -> Dict[str, Any]:
        p = self.manifest_path(split_id)
        if not p.exists():
            raise FileNotFoundError(f"split manifest not found: {p}")
        return json.loads(p.read_text())

    def write(self, *, split_id: str, indices: Any, manifest: Dict[str, Any]) -> SplitRef:
        d = self.split_dir(split_id)
        d.mkdir(parents=True, exist_ok=True)

        ip = self.indices_path(split_id)
        mp = self.manifest_path(split_id)

        torch.save(indices, str(ip))

        mp.write_text(json.dumps(manifest, indent=2, sort_keys=True))

        return SplitRef(
            split_id=split_id,
            indices_path=ip,
            manifest_path=mp,
            indices_hash=manifest["indices_hash"],
        )


def ensure_split_indices(
    *,
    artifact_store: ArtifactStore,
    split_spec: Dict[str, Any],
    builder,  # callable(split_id: str, split_dir: Path) -> indices
    cache_policy: str = "use",
) -> SplitRef:
    split_id = make_split_id(**split_spec)
    ss = SplitStore(artifact_store)
    split_dir = ss.split_dir(split_id)

    if cache_policy == "use" and ss.exists(split_id):
        man = ss.load_manifest(split_id)
        return SplitRef(
            split_id=split_id,
            indices_path=ss.indices_path(split_id),
            manifest_path=ss.manifest_path(split_id),
            indices_hash=man.get("indices_hash", ""),
        )

    indices = builder(split_id, split_dir)
    indices_hash = _hash_indices_obj(indices)

    manifest = {
        "kind": "split",
        "split_id": split_id,
        "split_spec": split_spec,
        "split_spec_hash": stable_hash_id({"kind": "split_spec", **split_spec}, prefix="spec"),
        "indices_hash": indices_hash,
    }
    return ss.write(split_id=split_id, indices=indices, manifest=manifest)
