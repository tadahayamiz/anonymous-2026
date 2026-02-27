# -*- coding: utf-8 -*-
# src/path_ssl_stability/aggregation.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from .features import FeatureBatch, FeatureCache


@dataclass(frozen=True)
class AggregationSpec:
    name: str  # "last" | "feat_mean_all" | "feat_mean_lastK"
    ckpt_group: str  # "last" | "all" | "lastK"
    normalize_after_avg: bool = True


def _l2_normalize(X: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return X / (X.norm(dim=1, keepdim=True) + eps)


def build_features_for_strategy(
    cache: FeatureCache,
    pretrain_id: str,
    ckpt_names: List[str],
    layer: str,
    split: str,
    *,
    normalize_after_avg: bool = True,
) -> FeatureBatch:
    batches = []
    for ckpt_name in ckpt_names:
        b = cache.get(pretrain_id, ckpt_name, layer, split)
        if b is None:
            raise FileNotFoundError(f"Cache miss: {pretrain_id}/{ckpt_name}/{layer}/{split}")
        batches.append(b)

    y = batches[0].y
    Xs = [b.X for b in batches]

    if len(Xs) == 1:
        return FeatureBatch(X=Xs[0], y=y)

    X = torch.stack(Xs, dim=0).mean(dim=0)
    if normalize_after_avg:
        X = _l2_normalize(X)
    return FeatureBatch(X=X, y=y)


def plan_aggregation_specs(normalize_after_avg: bool = True):
    return [
        AggregationSpec(name="last", ckpt_group="last", normalize_after_avg=normalize_after_avg),
        AggregationSpec(name="feat_mean_all", ckpt_group="all", normalize_after_avg=normalize_after_avg),
        AggregationSpec(name="feat_mean_lastK", ckpt_group="lastK", normalize_after_avg=normalize_after_avg),
    ]
