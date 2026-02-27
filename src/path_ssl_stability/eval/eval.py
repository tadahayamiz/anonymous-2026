# -*- coding: utf-8 -*-
"""Evaluation artifact management (eval_id).

This module is intentionally lightweight:
  - Assign a deterministic eval_id for a given evaluation spec.
  - Store evaluation outputs under artifacts/eval/{eval_id}/.

In this repo, "evaluation" typically means retrieval stability metrics computed
from cached kNN indices (index_id). A single evaluation run can depend on many
index_id values (e.g., multiple checkpoints). We therefore hash the *bundle* of
index IDs into an "index_bundle_id" and use that as the parent identifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from ..artifacts import ArtifactStore
from ..ids import make_eval_id, stable_hash_id
from ..utils import save_json


@dataclass(frozen=True)
class EvalRef:
    eval_id: str
    eval_dir: Path
    manifest_path: Path
    metrics_path: Path
    exemplars_path: Path | None = None


class EvalStore:
    def __init__(self, store: ArtifactStore):
        self.store = store

    def eval_dir(self, eval_id: str) -> Path:
        return self.store.eval_dir(eval_id)

    def manifest_path(self, eval_id: str) -> Path:
        return self.eval_dir(eval_id) / "manifest.json"

    def metrics_path(self, eval_id: str) -> Path:
        return self.eval_dir(eval_id) / "metrics.json"

    def exemplars_path(self, eval_id: str) -> Path:
        return self.eval_dir(eval_id) / "exemplars.json"

    def exists(self, eval_id: str) -> bool:
        return self.manifest_path(eval_id).exists() and self.metrics_path(eval_id).exists()

    def write(self, *, eval_id: str, manifest: Dict[str, Any], metrics: Dict[str, Any]) -> EvalRef:
        d = self.eval_dir(eval_id)
        d.mkdir(parents=True, exist_ok=True)
        mp = self.manifest_path(eval_id)
        xp = self.metrics_path(eval_id)
        save_json(manifest, mp)
        save_json(metrics, xp)
        return EvalRef(eval_id=eval_id, eval_dir=d, manifest_path=mp, metrics_path=xp)


def make_index_bundle_id(index_ids: Any) -> str:
    """Deterministic identifier for an index-id bundle.

    index_ids can be nested dicts/lists (as long as JSON-serializable).
    """
    return stable_hash_id({"kind": "index_bundle", "index_ids": index_ids}, prefix="indexbundle")


def ensure_eval(
    *,
    artifact_store: ArtifactStore,
    index_ids: Any,
    query_set_id: str,
    eval_cfg: Mapping[str, Any],
    metrics: Dict[str, Any],
    cache_policy: str = "use",  # use | refresh
    manifest_extra: Optional[Dict[str, Any]] = None,
) -> EvalRef:
    """Ensure eval artifacts exist.

    Parameters
    ----------
    index_ids:
        A JSON-serializable representation of all index IDs this evaluation
        depends on (often ckpt -> k -> index_id).
    query_set_id:
        Identifier for the evaluated query set (e.g., dataset_id:split_id:split).
    eval_cfg:
        Evaluation config relevant for reproducibility (k list, metric, pair_mode...).
    metrics:
        Evaluation output payload (typically what used to be written to retrieval_metrics.json).
    """

    es = EvalStore(artifact_store)
    index_bundle_id = make_index_bundle_id(index_ids)

    eval_id = make_eval_id(index_id=index_bundle_id, query_set_id=query_set_id, eval_cfg=eval_cfg)

    if cache_policy == "use" and es.exists(eval_id):
        d = es.eval_dir(eval_id)
        return EvalRef(
            eval_id=eval_id,
            eval_dir=d,
            manifest_path=es.manifest_path(eval_id),
            metrics_path=es.metrics_path(eval_id),
        )

    manifest: Dict[str, Any] = {
        "kind": "eval",
        "eval_id": eval_id,
        "index_bundle_id": index_bundle_id,
        "index_ids": index_ids,
        "query_set_id": query_set_id,
        "eval_cfg": dict(eval_cfg),
    }
    if manifest_extra:
        manifest.update(manifest_extra)

    return es.write(eval_id=eval_id, manifest=manifest, metrics=metrics)


def write_exemplars(
    *,
    artifact_store: ArtifactStore,
    eval_id: str,
    exemplars: Dict[str, Any],
    cache_policy: str = "use",  # use | refresh
) -> EvalRef:
    """Write exemplars under artifacts/eval/{eval_id}/exemplars.json.

    This is intentionally separated from ensure_eval(). The exemplar selection
    logic is figure- and paper-specific (exp03), while ensure_eval() is a
    general metric aggregation step (exp02).
    """
    es = EvalStore(artifact_store)
    if not es.eval_dir(eval_id).exists():
        raise FileNotFoundError(f"eval_dir not found for eval_id={eval_id}: {es.eval_dir(eval_id)}")

    xp = es.exemplars_path(eval_id)
    if cache_policy == "use" and xp.exists():
        return EvalRef(
            eval_id=eval_id,
            eval_dir=es.eval_dir(eval_id),
            manifest_path=es.manifest_path(eval_id),
            metrics_path=es.metrics_path(eval_id),
            exemplars_path=xp,
        )

    xp.parent.mkdir(parents=True, exist_ok=True)
    save_json(exemplars, xp)

    return EvalRef(
        eval_id=eval_id,
        eval_dir=es.eval_dir(eval_id),
        manifest_path=es.manifest_path(eval_id),
        metrics_path=es.metrics_path(eval_id),
        exemplars_path=xp,
    )
