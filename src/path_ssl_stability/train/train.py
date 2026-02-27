# -*- coding: utf-8 -*-
# src/path_ssl_stability/train.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from ..utils import JsonlLogger, TrainState, save_checkpoint


@dataclass(frozen=True)
class LatePhaseSampling:
    late_phase_ratio: float = 0.2
    every_n_steps: int = 200
    max_ckpts: int = 30


def pretrain_barlow_twins(
    model: nn.Module,
    loss_fn: nn.Module,
    loader,
    device: torch.device,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    logger: JsonlLogger,
    ckpt_dir,
    sampling: LatePhaseSampling,
    amp: bool = True,
    *,
    ssl_method: str = "bt",
    backbone: str = "resnet18",
) -> Dict[str, int]:
    model.train()
    scaler = GradScaler(enabled=amp)

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    late_start_step = int((1.0 - sampling.late_phase_ratio) * total_steps)

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    global_step = 0
    seen = 0

    pbar = tqdm(total=total_steps, desc="pretrain(BT)")
    for epoch in range(epochs):
        for (x12, _y) in loader:
            x1, x2 = x12
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            with autocast(enabled=amp):
                _h1, z1 = model(x1)
                _h2, z2 = model(x2)
                loss = loss_fn(z1, z2)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x1.size(0)
            seen += bs
            global_step += 1

            logger.log({
                "epoch": epoch,
                "step": global_step,
                "loss": float(loss.detach().cpu()),
                "seen_samples": int(seen),
                "late_phase": int(global_step >= late_start_step),
            })

            # late-phase checkpoint sampling
            if global_step >= late_start_step:
                if (global_step - late_start_step) % sampling.every_n_steps == 0:
                    if saved < sampling.max_ckpts:
                        state = TrainState(epoch=epoch, step=global_step, seen_samples=seen)
                        ckpt_path = ckpt_dir / f"step_{global_step:06d}.pt"
                        save_checkpoint(
                            ckpt_path,
                            model=model,
                            optimizer=optimizer,
                            state=state,
                            extra={
                                "loss": float(loss.detach().cpu()),
                                "ssl_method": ssl_method,
                                "backbone": backbone,
                                # for ViT runs later, you can also add:
                                # "vit_name": "vit_small_patch16_224",
                            },
                        )
                        saved += 1

            pbar.update(1)

            if saved >= sampling.max_ckpts and global_step >= late_start_step:
                break

        if saved >= sampling.max_ckpts and global_step >= late_start_step:
            break

    pbar.close()
    return {
        "total_steps": total_steps,
        "late_start_step": late_start_step,
        "saved_ckpts": saved,
        "seen_samples": seen,
    }


def pretrain_simsiam(
    model: nn.Module,
    loss_fn: nn.Module,
    loader,
    device: torch.device,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    logger: JsonlLogger,
    ckpt_dir,
    sampling: LatePhaseSampling,
    amp: bool = True,
    *,
    ssl_method: str = "simsiam",
    backbone: str = "resnet18",
) -> Dict[str, int]:
    """
    SimSiam pretraining loop with the same late-phase checkpoint sampling behavior as BT.

    Expected model forward:
      (h, z, p) = model(x)
    Expected loss_fn signature:
      loss = loss_fn(p1, z2, p2, z1)
    """
    model.train()
    scaler = GradScaler(enabled=amp)

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    late_start_step = int((1.0 - sampling.late_phase_ratio) * total_steps)

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    global_step = 0
    seen = 0

    pbar = tqdm(total=total_steps, desc="pretrain(SimSiam)")
    for epoch in range(epochs):
        for (x12, _y) in loader:
            x1, x2 = x12
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            with autocast(enabled=amp):
                _h1, z1, p1 = model(x1)
                _h2, z2, p2 = model(x2)
                loss = loss_fn(p1, z2, p2, z1)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x1.size(0)
            seen += bs
            global_step += 1

            logger.log({
                "epoch": epoch,
                "step": global_step,
                "loss": float(loss.detach().cpu()),
                "seen_samples": int(seen),
                "late_phase": int(global_step >= late_start_step),
            })

            # late-phase checkpoint sampling
            if global_step >= late_start_step:
                if (global_step - late_start_step) % sampling.every_n_steps == 0:
                    if saved < sampling.max_ckpts:
                        state = TrainState(epoch=epoch, step=global_step, seen_samples=seen)
                        ckpt_path = ckpt_dir / f"step_{global_step:06d}.pt"
                        save_checkpoint(
                            ckpt_path,
                            model=model,
                            optimizer=optimizer,
                            state=state,
                            extra={
                                "loss": float(loss.detach().cpu()),
                                "ssl_method": ssl_method,
                                "backbone": backbone,
                            },
                        )
                        saved += 1

            pbar.update(1)

            if saved >= sampling.max_ckpts and global_step >= late_start_step:
                break

        if saved >= sampling.max_ckpts and global_step >= late_start_step:
            break

    pbar.close()
    return {
        "total_steps": total_steps,
        "late_start_step": late_start_step,
        "saved_ckpts": saved,
        "seen_samples": seen,
    }
