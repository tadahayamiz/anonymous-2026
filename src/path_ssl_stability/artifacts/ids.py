# -*- coding: utf-8 -*-
"""Stable IDs for artifacts.

This repo benefits from *deterministic* identifiers for:
  - dataset splits (split_id)
  - feature dumps (feat_id)
  - ANN indices (index_id)
  - evaluation outputs (eval_id)

IDs are derived from a canonical JSON serialization and SHA1.

Why SHA1?
  - Deterministic and widely available.
  - Cryptographic strength is not required here; we need collision resistance
    for practical reproducibility.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional


def stable_json_dumps(obj: Any) -> str:
    """Canonical JSON string for hashing."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha1_hex(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def short_hash(obj: Any, n: int = 12) -> str:
    return sha1_hex(stable_json_dumps(obj))[:n]


def stable_hash_id(obj: Any, prefix: str | None = None, n: int = 12) -> str:
    """Stable short hash ID with optional prefix."""
    h = short_hash(obj, n=n)
    return f"{prefix}_{h}" if prefix else h


def make_dataset_id(dataset_meta: Mapping[str, Any]) -> str:
    """Best-effort dataset identifier.

    Recommend passing an explicit dataset_id in configs.
    This function is a fallback to keep the pipeline usable.
    """
    kind = str(dataset_meta.get("kind", "dataset")).lower()
    # Keep it readable, but still stable across minor key ordering differences.
    core = {
        "kind": kind,
        "data_root": str(dataset_meta.get("data_root", "")),
        "h5_path_template": dataset_meta.get("h5_path_template", None),
        "images_key": dataset_meta.get("images_key", "images"),
        "labels_key": dataset_meta.get("labels_key", "labels"),
    }
    return f"{kind}_{short_hash(core, n=10)}"


def make_split_id(
    *,
    dataset_id: str,
    img_size: int,
    indices_seed: int,
    n_samples: Optional[int],
) -> str:
    meta = {
        "dataset_id": dataset_id,
        "img_size": int(img_size),
        "indices_seed": int(indices_seed),
        "n_samples": None if n_samples is None else int(n_samples),
    }
    return f"split_{short_hash(meta)}"


def make_feat_id(
    *,
    dataset_id: str,
    split_id: str,
    pretrain_id: str,
    ckpt_name: str,
    layer: str,
    dtype: str,
) -> str:
    meta = {
        "dataset_id": dataset_id,
        "split_id": split_id,
        "pretrain_id": pretrain_id,
        "ckpt": ckpt_name,
        "layer": layer,
        "dtype": dtype,
    }
    return f"feat_{short_hash(meta)}"


def make_index_id(*, feat_id: str, backend: str, metric: str, k: int, extra: Dict[str, Any] | None = None) -> str:
    meta: Dict[str, Any] = {
        "feat_id": feat_id,
        "backend": backend,
        "metric": metric,
        "k": int(k),
        "extra": extra or {},
    }
    return f"index_{short_hash(meta)}"


def make_eval_id(*, index_id: str, query_set_id: str, eval_cfg: Mapping[str, Any]) -> str:
    meta = {
        "index_id": index_id,
        "query_set_id": query_set_id,
        "eval_cfg": dict(eval_cfg),
    }
    return f"eval_{short_hash(meta)}"
