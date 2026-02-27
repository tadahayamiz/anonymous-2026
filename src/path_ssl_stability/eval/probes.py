# -*- coding: utf-8 -*-
# src/path_ssl_stability/probes.py
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def zscore_fit(X: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.maximum(sd, eps)
    return mu, sd


def zscore_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def ridge_closed_form(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """
    Multi-class ridge via one-vs-rest on logits (closed form):
      W = (X^T X + lam I)^(-1) X^T Y
    """
    n, d = X.shape
    classes = int(y.max()) + 1
    Y = np.zeros((n, classes), dtype=np.float32)
    Y[np.arange(n), y] = 1.0
    A = X.T @ X + lam * np.eye(d, dtype=np.float32)
    B = X.T @ Y
    W = np.linalg.solve(A, B)  # (d, C)
    return W


def ridge_predict_logits(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return X @ W


def _auc_ovr(y_true: np.ndarray, logits: np.ndarray) -> float:
    """
    Minimal AUC-OVR using sklearn if available; otherwise fallback to accuracy.
    """
    try:
        from sklearn.metrics import roc_auc_score  # type: ignore
        y_onehot = np.zeros_like(logits, dtype=np.float32)
        y_onehot[np.arange(len(y_true)), y_true] = 1.0
        return float(roc_auc_score(y_onehot, logits, average="macro"))
    except Exception:
        pred = logits.argmax(axis=1)
        return float((pred == y_true).mean())


def _acc(y_true: np.ndarray, logits: np.ndarray) -> float:
    pred = logits.argmax(axis=1)
    return float((pred == y_true).mean())


def ridge_eval(
    Xtr: torch.Tensor, ytr: torch.Tensor,
    Xva: torch.Tensor, yva: torch.Tensor,
    Xte: torch.Tensor, yte: torch.Tensor,
    *,
    lam: float = 1.0,
    standardize: bool = True,
    metric: str = "auc",
) -> Dict[str, float]:
    Xtrn = _to_numpy(Xtr).astype(np.float32)
    Xvan = _to_numpy(Xva).astype(np.float32)
    Xten = _to_numpy(Xte).astype(np.float32)
    ytrn = _to_numpy(ytr).astype(np.int64)
    yvan = _to_numpy(yva).astype(np.int64)
    yten = _to_numpy(yte).astype(np.int64)

    if standardize:
        mu, sd = zscore_fit(Xtrn)
        Xtrn = zscore_apply(Xtrn, mu, sd)
        Xvan = zscore_apply(Xvan, mu, sd)
        Xten = zscore_apply(Xten, mu, sd)

    W = ridge_closed_form(Xtrn, ytrn, lam)
    log_va = ridge_predict_logits(Xvan, W)
    log_te = ridge_predict_logits(Xten, W)

    if metric == "auc":
        va = _auc_ovr(yvan, log_va)
        te = _auc_ovr(yten, log_te)
    else:
        va = _acc(yvan, log_va)
        te = _acc(yten, log_te)

    return {"val": va, "test": te}


def knn_eval(
    Xtr: torch.Tensor, ytr: torch.Tensor,
    Xva: torch.Tensor, yva: torch.Tensor,
    Xte: torch.Tensor, yte: torch.Tensor,
    *,
    k: int = 20,
    metric: str = "auc",
    batch_size: int = 2048,
) -> Dict[str, float]:
    """
    kNN classifier using cosine similarity (L2-normalized dot product).
    Returns dict with keys: {"val":..., "test":...}
    """
    device = Xtr.device

    def _l2norm(X: torch.Tensor) -> torch.Tensor:
        return X / (X.norm(dim=1, keepdim=True) + 1e-12)

    Xtrn = _l2norm(Xtr.float())
    Xvan = _l2norm(Xva.float())
    Xten = _l2norm(Xte.float())
    ytrn = ytr.long()
    yvan = yva.long()
    yten = yte.long()

    num_classes = int(torch.max(ytrn).item()) + 1

    def _predict_logits(Xq: torch.Tensor) -> torch.Tensor:
        # logits as vote counts (or similarity-sum) per class
        logits_all = []
        for i in range(0, Xq.size(0), batch_size):
            q = Xq[i:i+batch_size].to(device, non_blocking=True)
            # cosine sim = dot since normalized
            sim = q @ Xtrn.T  # (B, Ntr)
            vals, idx = torch.topk(sim, k=min(k, sim.size(1)), dim=1, largest=True)
            neigh_y = ytrn[idx]  # (B, k)

            # vote by similarity-sum
            logits = torch.zeros((q.size(0), num_classes), device=device, dtype=torch.float32)
            logits.scatter_add_(1, neigh_y, vals)
            logits_all.append(logits.detach().cpu())
        return torch.cat(logits_all, dim=0)

    def _acc_torch(y_true: torch.Tensor, logits: torch.Tensor) -> float:
        pred = torch.argmax(logits, dim=1)
        return float((pred == y_true).float().mean().item())

    def _auc_ovr_torch(y_true: torch.Tensor, logits: torch.Tensor) -> float:
        # fallback to sklearn if available; otherwise accuracy
        try:
            import numpy as _np
            from sklearn.metrics import roc_auc_score  # type: ignore
            y_true_np = y_true.numpy().astype(int)
            logits_np = logits.numpy().astype(float)
            y_onehot = _np.zeros_like(logits_np, dtype=_np.float32)
            y_onehot[_np.arange(len(y_true_np)), y_true_np] = 1.0
            return float(roc_auc_score(y_onehot, logits_np, average="macro"))
        except Exception:
            return _acc_torch(y_true, logits)

    log_va = _predict_logits(Xvan.to(device))
    log_te = _predict_logits(Xten.to(device))

    if metric == "auc":
        va = _auc_ovr_torch(yvan.cpu(), log_va)
        te = _auc_ovr_torch(yten.cpu(), log_te)
    else:
        va = _acc_torch(yvan.cpu(), log_va)
        te = _acc_torch(yten.cpu(), log_te)

    return {"val": va, "test": te}
