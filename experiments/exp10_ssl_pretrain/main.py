# experiments/exp10_ssl_pretrain/main.py
from __future__ import annotations

import platform
from collections import deque
from typing import Any, Dict

import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from path_ssl_stability.data import AugmentPreset, TwoCropTransform, build_ssl_loader
from path_ssl_stability.data.aug_policy import resolve_aug_name, resolve_bt_params
from path_ssl_stability.io import RunPaths, dump_json, dump_yaml
from path_ssl_stability.models.factory import build_ssl_components, ema_update
from path_ssl_stability.utils import JsonlLogger, TrainState, save_checkpoint, set_seed


def _train_get(tr_cfg: Dict[str, Any], cfg: Dict[str, Any], key: str, default: Any) -> Any:
    """Resolve training hyperparameters with exp10-style top-level fallbacks.

    exp10 historically used top-level keys like `amp`, `lr`, and `epochs`.
    exp12 stores them under cfg["train"]. This helper prevents silent mismatches when
    users reuse exp10-style configs for exp12.
    """
    return tr_cfg.get(key, cfg.get(key, default))


def run(cfg: Dict[str, Any]) -> None:
    # Keep CPU runs deterministic and avoid rare thread deadlocks in minimal CI.
    torch.set_num_threads(int(cfg.get("num_threads", 1)))

    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_name = cfg.get("exp_name", "exp10_ssl_pretrain")
    run_name = cfg.get("run_name", f"seed{seed}")
    rp = RunPaths.build(
        cfg["output_root"],
        exp_name,
        run_name,
        add_timestamp=bool(cfg.get("append_timestamp", False)),
    )
    rp.run_dir().mkdir(parents=True, exist_ok=True)
    dump_yaml(rp.config_snapshot_path(), cfg)
    dump_json(
        rp.meta_path(),
        {
            "device": str(device),
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "seed": seed,
        },
    )

    # -----------------
    # Data
    # -----------------
    tr_cfg = cfg.get("train", {}) or {}

    # Regime (optional semantic label + n_samples cap)
    regime = cfg.get("regime", {}) or {}
    regime_name = str(regime.get("name", "") or "").lower()
    regime_n_samples = int(regime.get("n_samples", 0) or 0)

    # Guard against accidental "smoke" label on large runs (operational hygiene).
    # The training itself is controlled by n_samples, but the name is used for
    # run management and should remain consistent.
    if regime_name == "smoke" and regime_n_samples >= 200_000:
        raise ValueError(
            "regime.name=smoke with large n_samples detected. "
            "Use a non-smoke config (e.g., regime.name=large) for real runs."
        )

    # -----------------
    # Strict config validation (avoid silent defaults)
    # -----------------
    req = {
        "ssl.method": ((cfg.get("ssl") or {}).get("method")),
        "model.backbone": ((cfg.get("model") or {}).get("backbone")),
        "model.proj_hidden_dim": ((cfg.get("model") or {}).get("proj_hidden_dim")),
        "model.proj_out_dim": ((cfg.get("model") or {}).get("proj_out_dim")),
        "train.lr": _train_get(tr_cfg, cfg, "lr", None),
        "train.weight_decay": _train_get(tr_cfg, cfg, "weight_decay", None),
    }
    missing = [k for k,v in req.items() if v is None or (isinstance(v,str) and not v.strip())]
    if missing:
        raise ValueError(f"Missing required config keys (would cause silent drift): {missing}")

    img_size = int(_train_get(tr_cfg, cfg, "img_size", 96))
    batch_size = int(_train_get(tr_cfg, cfg, "batch_size", 64))
    num_workers = int(_train_get(tr_cfg, cfg, "num_workers", 2))
    split = str(cfg.get("split", "train"))

    ds_cfg = cfg.get("dataset", {}) or {}
    dataset_kind = str(ds_cfg.get("kind", "imagefolder"))
    data_root = str(ds_cfg.get("data_root", "."))
    dataset_kwargs = {k: v for k, v in ds_cfg.items() if k not in {"kind", "data_root"}}

    # Use the same two-crop augmentation preset as BT experiments when available.
    # For the toy dataset (pytest), keep it minimal and avoid torchvision dependency.
    if dataset_kind.lower() == "toy":
        t = None
    else:
        aug = AugmentPreset(img_size=img_size)
        method = str(((cfg.get("ssl") or {}).get("method")) or "bt").lower()

        # Policy resolution is kept torchvision-free and unit-tested.
        name = resolve_aug_name(cfg, method=method)

        if name == "bt":
            # Use repository-canonical BT defaults unless overridden.
            cj, gb = resolve_bt_params(cfg)
            base_t = aug.bt(color_jitter_strength=cj, gaussian_blur=gb)
        elif name == "weak":
            base_t = aug.weak()
        elif name == "strong":
            base_t = aug.strong()
        else:
            raise ValueError(f"Unknown aug: {name}")
        t = TwoCropTransform(base_t)

    loader, _n_ds = build_ssl_loader(
        data_root=data_root,
        split=split,
        transform=t,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        n_samples=regime_n_samples or None,
        seed=seed,
        drop_last=True,
        dataset_kind=dataset_kind,
        dataset_kwargs=dataset_kwargs,
    )

    # -----------------
    # Model / Loss
    # -----------------
    built = build_ssl_components(cfg)
    model = built.model.to(device)
    teacher = built.teacher.to(device) if built.teacher is not None else None
    loss_fn = built.loss.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(_train_get(tr_cfg, cfg, "lr", 1e-3)),
        weight_decay=float(_train_get(tr_cfg, cfg, "weight_decay", 1e-6)),
    )

    amp = bool(_train_get(tr_cfg, cfg, "amp", True))
    scaler = GradScaler(enabled=amp)

    # Fail-fast on non-finite loss by default for long runs.
    fail_on_nonfinite = bool(_train_get(tr_cfg, cfg, "fail_on_nonfinite", True))

    logger = JsonlLogger(rp.log_path())

    # -----------------
    # Checkpoint sampling (optional)
    # -----------------
    sampling = cfg.get("checkpoint_sampling", None)
    ckpt_buf = deque()
    if sampling is not None:
        sampling = sampling or {}
        late_phase_ratio = float(sampling.get("late_phase_ratio", 0.0))
        every_n_steps = int(sampling.get("every_n_steps", 0))
        max_ckpts = int(sampling.get("max_ckpts", 0))
        rolling_keep_last = bool(sampling.get("rolling_keep_last", True))
        stop_when_buffer_full = bool(sampling.get("stop_when_buffer_full", False))

        # Checkpoint payload size control
        save_optimizer = bool(sampling.get("save_optimizer", True))

        # Plateau-style early stop (supports legacy rel-delta and EMA-plateau modes)
        es = sampling.get("early_stop", {}) or {}
        es_enabled = bool(es.get("enabled", False))

        # Legacy mode (rel-delta + patience on raw loss)
        es_rel_delta = float(es.get("rel_delta", 0.0))
        es_no_improve_steps = int(es.get("no_improve_steps", 0))
        es_post_plateau_steps = int(es.get("post_plateau_steps", 0))
        es_require_buffer_full = bool(es.get("require_buffer_full", False))

        # EMA plateau mode (recommended for early-stop neighborhood sampling)
        es_ema_alpha = float(es.get("ema_alpha", 0.0) or 0.0)
        es_improve_window_steps = int(es.get("improve_window_steps", 0) or 0)
        es_min_rel_improve = float(es.get("min_rel_improve", 0.0) or 0.0)
        es_patience_windows = int(es.get("patience_windows", 0) or 0)
        es_warmup_steps = int(es.get("warmup_steps", 0) or 0)
        es_require_pre_buffer_full = bool(es.get("require_pre_buffer_full", True))
        es_mode = str(es.get("mode", "") or "").lower()
        es_use_ema_plateau = bool(
            es_mode in {"ema_plateau", "ema_plateau_window"}
            or es_ema_alpha > 0.0
            or es_improve_window_steps > 0
        )
    else:
        late_phase_ratio = 0.0
        every_n_steps = 0
        max_ckpts = 0
        rolling_keep_last = True
        stop_when_buffer_full = False

        save_optimizer = True

        es_enabled = False
        es_rel_delta = 0.0
        es_no_improve_steps = 0
        es_post_plateau_steps = 0
        es_require_buffer_full = False

        es_ema_alpha = 0.0
        es_improve_window_steps = 0
        es_min_rel_improve = 0.0
        es_patience_windows = 0
        es_warmup_steps = 0
        es_require_pre_buffer_full = True
        es_mode = ""
        es_use_ema_plateau = False

    epochs = int(_train_get(tr_cfg, cfg, "epochs", 1))
    global_step = 0
    model.train()
    if teacher is not None:
        teacher.eval()

    # Ensure checkpoint dir exists before training (for periodic saves)
    rp.ckpt_dir().mkdir(parents=True, exist_ok=True)

    tqdm_disable = bool(cfg.get("tqdm_disable", True))

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    late_start_step = int((1.0 - late_phase_ratio) * total_steps) if late_phase_ratio > 0 else 0

    stop_training = False

    # Early-stop state (plateau detection)
    best_loss: float | None = None
    no_improve = 0

    loss_ema: float | None = None
    ema_hist = deque()
    plateau_windows = 0

    plateau_step: int | None = None
    plateau_reason: str | None = None

    # When using EMA-plateau window sampling: keep last pre_ckpts then collect post_ckpts.
    post_ckpts_paths = []
    plateau_ckpt_written = False

    pbar = tqdm(
        total=total_steps,
        desc=f"ssl_pretrain[{built.method}:{built.backbone}]",
        disable=tqdm_disable,
    )
    for epoch in range(epochs):
        for (x12, _y) in loader:
            x1, x2 = x12
            x1 = x1.to(device, non_blocking=True).float()
            x2 = x2.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=amp):
                if built.method == "bt":
                    _h1, z1 = model(x1)
                    _h2, z2 = model(x2)
                    loss = loss_fn(z1, z2)

                elif built.method == "simsiam":
                    _h1, z1, p1 = model(x1)
                    _h2, z2, p2 = model(x2)
                    loss = loss_fn(p1, z2, p2, z1)

                elif built.method == "dino":
                    if teacher is None:
                        raise RuntimeError("DINO requires a teacher network")
                    _hs1, s1 = model(x1)
                    _hs2, s2 = model(x2)
                    with torch.no_grad():
                        _ht1, t1 = teacher(x1)
                        _ht2, t2 = teacher(x2)
                    loss = loss_fn([s1, s2], [t1, t2])
                else:
                    raise ValueError(f"Unknown ssl.method: {built.method}")

            # Fail fast if loss becomes non-finite (before backward/optimizer step).
            if fail_on_nonfinite and not torch.isfinite(loss.detach()):
                raise RuntimeError(
                    f"Non-finite loss detected at step={global_step+1} epoch={epoch}: {loss.detach().cpu().item()}"
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # EMA update for DINO teacher
            if built.method == "dino" and teacher is not None:
                ema_m = float((cfg.get("ssl") or {}).get("ema_momentum", 0.996))
                ema_update(teacher, model, momentum=ema_m)

            global_step += 1
            logger.log({"epoch": epoch, "step": global_step, "loss": float(loss.detach().cpu())})
            pbar.update(1)

            # -----------------
            # Early-stop plateau detection
            # -----------------
            if es_enabled and torch.isfinite(loss.detach()):
                cur = float(loss.detach().cpu())

                if es_use_ema_plateau:
                    # EMA of scalar training loss
                    if loss_ema is None:
                        loss_ema = cur
                    else:
                        a = float(es_ema_alpha)
                        # If alpha is not set, fall back to a reasonable default.
                        if a <= 0.0 or a >= 1.0:
                            a = 0.01
                        loss_ema = (1.0 - a) * float(loss_ema) + a * cur

                    # Track improvement over a fixed window (in steps)
                    if es_improve_window_steps > 0:
                        ema_hist.append(float(loss_ema))
                        if len(ema_hist) > es_improve_window_steps + 1:
                            ema_hist.popleft()

                        if (
                            global_step >= es_warmup_steps
                            and len(ema_hist) == es_improve_window_steps + 1
                        ):
                            base = float(ema_hist[0])
                            now = float(ema_hist[-1])
                            eps = 1e-12
                            rel_impr = (base - now) / max(base, eps)
                            if rel_impr < float(es_min_rel_improve):
                                plateau_windows += 1
                            else:
                                plateau_windows = 0

                            # Confirm plateau if (optionally) the pre-buffer is already filled
                            if (
                                plateau_step is None
                                and es_patience_windows > 0
                                and plateau_windows >= es_patience_windows
                            ):
                                if not (es_require_pre_buffer_full and rolling_keep_last and max_ckpts > 0):
                                    plateau_step = global_step
                                    plateau_reason = "ema_plateau"
                                else:
                                    # defer setting plateau_step until pre-buffer is filled (handled below)
                                    plateau_reason = "ema_plateau_pending"
                    else:
                        # If window is not configured, fall back to legacy patience on EMA
                        if best_loss is None:
                            best_loss = float(loss_ema)
                            no_improve = 0
                        else:
                            thr = best_loss * (1.0 - float(es_rel_delta))
                            if float(loss_ema) < thr:
                                best_loss = float(loss_ema)
                                no_improve = 0
                            else:
                                no_improve += 1
                        if plateau_step is None and es_no_improve_steps > 0 and no_improve >= es_no_improve_steps:
                            plateau_step = global_step
                            plateau_reason = "ema_rel_delta"

                else:
                    # Legacy mode: raw-loss rel-delta after late_start_step
                    if global_step >= late_start_step:
                        if best_loss is None:
                            best_loss = cur
                            no_improve = 0
                        else:
                            thr = best_loss * (1.0 - es_rel_delta)
                            if cur < thr:
                                best_loss = cur
                                no_improve = 0
                            else:
                                no_improve += 1

                        if plateau_step is None and es_no_improve_steps > 0 and no_improve >= es_no_improve_steps:
                            plateau_step = global_step
                            plateau_reason = "raw_rel_delta"

                        if plateau_step is not None and es_post_plateau_steps > 0:
                            if global_step - plateau_step >= es_post_plateau_steps:
                                if es_require_buffer_full and rolling_keep_last and len(ckpt_buf) < max_ckpts:
                                    pass
                                else:
                                    stop_training = True

            # -----------------
            # Periodic checkpoint sampling
            # -----------------
            if every_n_steps > 0 and max_ckpts > 0:
                # When using EMA-plateau early-stop window sampling, sample from the start
                sample_allowed = True
                if not es_use_ema_plateau:
                    sample_allowed = global_step >= late_start_step

                if sample_allowed and (global_step % every_n_steps == 0):
                    state = TrainState(epoch=epoch, step=global_step, seen_samples=int(global_step * batch_size))
                    ckpt_path = rp.ckpt_dir() / f"step_{global_step:06d}.pt"
                    extra = dict(built.extra)
                    extra["loss"] = float(loss.detach().cpu())
                    if loss_ema is not None:
                        extra["loss_ema"] = float(loss_ema)

                    save_checkpoint(
                        ckpt_path,
                        model=model,
                        optimizer=optimizer if save_optimizer else None,
                        state=state,
                        extra=extra,
                        save_optimizer=save_optimizer,
                    )

                    if es_use_ema_plateau and es_enabled:
                        # Symmetric window around plateau: keep last pre_ckpts, then collect post_ckpts and stop.
                        pre_keep = int((max_ckpts // 2) if max_ckpts > 1 else max_ckpts)
                        post_keep = int(max_ckpts - pre_keep)
                        pre_keep = int((sampling.get("pre_ckpts", pre_keep) if sampling is not None else pre_keep))
                        post_keep = int((sampling.get("post_ckpts", post_keep) if sampling is not None else post_keep))

                        # Reuse ckpt_buf as pre-buffer until plateau is hit, then as immutable kept list.
                        # We keep paths in ckpt_buf, but once plateau is detected we stop deleting.
                        if plateau_step is None and plateau_reason == "ema_plateau_pending":
                            # If plateau condition was met but buffer not yet full, confirm once full.
                            if not (es_require_pre_buffer_full and len(ckpt_buf) < pre_keep):
                                plateau_step = global_step
                                plateau_reason = "ema_plateau"

                        if plateau_step is None:
                            # Pre-plateau: rolling keep last pre_keep
                            if rolling_keep_last:
                                if len(ckpt_buf) >= pre_keep:
                                    old = ckpt_buf.popleft()
                                    try:
                                        old.unlink()
                                    except FileNotFoundError:
                                        pass
                            ckpt_buf.append(ckpt_path)
                        else:
                            # Plateau reached: freeze pre-buffer, then collect post checkpoints
                            if (not plateau_ckpt_written) and global_step >= plateau_step:
                                # First ckpt at/after plateau is the center (first post)
                                plateau_ckpt_written = True

                            if plateau_ckpt_written:
                                post_ckpts_paths.append(ckpt_path)

                            # Stop once we have enough post ckpts
                            if plateau_ckpt_written and len(post_ckpts_paths) >= post_keep:
                                stop_training = True

                    else:
                        # Legacy rolling behavior
                        if rolling_keep_last:
                            if len(ckpt_buf) >= max_ckpts:
                                old = ckpt_buf.popleft()
                                try:
                                    old.unlink()
                                except FileNotFoundError:
                                    pass
                            ckpt_buf.append(ckpt_path)

                        if stop_when_buffer_full and rolling_keep_last and len(ckpt_buf) >= max_ckpts:
                            stop_training = True
                            break

        if stop_training:
            break

    pbar.close()

    # Write plateau metadata for reproducibility
    if es_enabled and es_use_ema_plateau and plateau_step is not None:
        kept_pre = [p.name for p in ckpt_buf]
        # NOTE: post_ckpts are tracked locally during training (post_ckpts_paths).
        # Do not rely on an attribute on `run` (which may not be set), otherwise
        # plateau.json can silently miss post-window checkpoints.
        kept_post = [p.name for p in post_ckpts_paths]
        dump_json(
            rp.run_dir() / "plateau.json",
            {
                "plateau_step": int(plateau_step),
                "plateau_reason": str(plateau_reason or ""),
                "ema_alpha": float(es_ema_alpha) if es_ema_alpha else 0.01,
                "improve_window_steps": int(es_improve_window_steps),
                "min_rel_improve": float(es_min_rel_improve),
                "patience_windows": int(es_patience_windows),
                "warmup_steps": int(es_warmup_steps),
                "pre_ckpts": kept_pre,
                "post_ckpts": kept_post,
            },
        )

    # -----------------
    # Save
    # -----------------
    rp.ckpt_dir().mkdir(parents=True, exist_ok=True)
    if bool((cfg.get("checkpoint") or {}).get("save_last", True)):
        state = TrainState(epoch=epochs, step=global_step, seen_samples=int(global_step * batch_size))
        save_checkpoint(
            rp.ckpt_dir() / "last.pt",
            model=model,
            optimizer=optimizer if bool((cfg.get("checkpoint") or {}).get("save_last_optimizer", True)) else None,
            state=state,
            extra=built.extra,
            save_optimizer=bool((cfg.get("checkpoint") or {}).get("save_last_optimizer", True)),
        )

    if bool(cfg.get("write_done_file", True)):
        (rp.run_dir() / "DONE").write_text("ok\n", encoding="utf-8")
