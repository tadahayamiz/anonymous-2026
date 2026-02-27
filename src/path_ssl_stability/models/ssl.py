# -*- coding: utf-8 -*-
# src/path_ssl_stability/ssl.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class BarlowTwinsLoss(nn.Module):
    def __init__(self, lambda_offdiag: float = 0.005, eps: float = 1e-5):
        super().__init__()
        self.lambda_offdiag = lambda_offdiag
        self.eps = eps

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        B, _D = z1.shape

        z1 = (z1 - z1.mean(dim=0)) / (z1.std(dim=0) + self.eps)
        z2 = (z2 - z2.mean(dim=0)) / (z2.std(dim=0) + self.eps)

        c = (z1.T @ z2) / B

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = (c.pow(2).sum() - torch.diagonal(c).pow(2).sum())

        return on_diag + self.lambda_offdiag * off_diag


# --- SimSiam ---
def _neg_cos_sim(p: torch.Tensor, z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Negative cosine similarity (SimSiam).
    p: predictor output (B, D)
    z: target projection (B, D) (typically stopgrad)
    """
    p = F.normalize(p, dim=1, eps=eps)
    z = F.normalize(z, dim=1, eps=eps)
    return -(p * z).sum(dim=1).mean()


class SimSiamLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, p1: torch.Tensor, z2: torch.Tensor, p2: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
        # stop-grad on targets (z1/z2)
        z1 = z1.detach()
        z2 = z2.detach()
        return 0.5 * (_neg_cos_sim(p1, z2) + _neg_cos_sim(p2, z1))


# --- DINO ---
class DINOLoss(nn.Module):
    """DINO loss (two-crop, teacher-student).

    Minimal implementation intended for patch-level SSL.
    Maintains an EMA "center" buffer for teacher outputs.
    """

    def __init__(
        self,
        out_dim: int,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.teacher_temp = float(teacher_temp)
        self.student_temp = float(student_temp)
        self.center_momentum = float(center_momentum)

        self.register_buffer("center", torch.zeros(1, self.out_dim))

    @torch.no_grad()
    def _update_center(self, teacher_logits: torch.Tensor) -> None:
        # teacher_logits: (B, D)
        batch_center = teacher_logits.mean(dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center * (1.0 - self.center_momentum))

    def forward(
        self,
        student_logits: list[torch.Tensor],
        teacher_logits: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(student_logits) == 0 or len(teacher_logits) == 0:
            raise ValueError("student_logits and teacher_logits must be non-empty")

        # Teacher probs (no grad)
        with torch.no_grad():
            t_all = [t.detach() for t in teacher_logits]
            t_probs = [F.softmax((t - self.center) / self.teacher_temp, dim=-1) for t in t_all]
            self._update_center(torch.cat(t_all, dim=0))

        # Student log-probs
        s_logp = [F.log_softmax(s / self.student_temp, dim=-1) for s in student_logits]

        n_terms = 0
        loss = 0.0
        for i, s in enumerate(s_logp):
            for j, t in enumerate(t_probs):
                if i == j:
                    continue
                loss = loss + (-t * s).sum(dim=1).mean()
                n_terms += 1

        if n_terms == 0:
            loss = (-t_probs[0] * s_logp[0]).sum(dim=1).mean()
            n_terms = 1

        return loss / float(n_terms)
