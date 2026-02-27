# -*- coding: utf-8 -*-
# src/path_ssl_stability/utils.py
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int) -> None:
    """Best-effort seeding for PyTorch experiments."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # type: ignore
    except Exception:
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    try:
        # Prefer reproducibility over speed for research code.
        # NOTE: Setting benchmark=True can introduce nondeterminism.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass

    # Optional strict determinism (may raise if a nondeterministic op is used).
    # Enable via environment variable to avoid surprising failures in production.
    try:
        if os.environ.get("PSS_DETERMINISTIC", "0") == "1":
            torch.use_deterministic_algorithms(True)
    except Exception:
        pass


# -------------------------
# Time / paths
# -------------------------
def now_tag(fmt: str = "%Y%m%d-%H%M%S") -> str:
    return datetime.now().strftime(fmt)


def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# -------------------------
# Records (json/csv)
# -------------------------
def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: Union[str, Path], indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=indent, ensure_ascii=False, default=_to_jsonable),
        encoding="utf-8",
    )


def append_csv_row(path: Union[str, Path], row: Mapping[str, Any]) -> None:
    """Append a row to CSV (write header if file doesn't exist)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header_exists = path.exists()
    keys = list(row.keys())

    def _escape(x: Any) -> str:
        s = "" if x is None else str(x)
        if any(c in s for c in [",", '"', "\n", "\r"]):
            s = s.replace('"', '""')
            return f'"{s}"'
        return s

    with path.open("a", encoding="utf-8") as f:
        if not header_exists:
            f.write(",".join(keys) + "\n")
        f.write(",".join(_escape(row[k]) for k in keys) + "\n")


# -------------------------
# Training helpers
# -------------------------
@dataclass
class TrainState:
    epoch: int
    step: int
    seen_samples: int


def save_checkpoint(
    path: Union[str, Path],
    model,  # torch.nn.Module
    optimizer,  # torch.optim.Optimizer | None
    state: TrainState,
    extra: Optional[Dict[str, Any]] = None,
    *,
    save_optimizer: bool = True,
) -> None:
    """Torch checkpoint saver."""
    from pathlib import Path as _Path

    import torch  # type: ignore

    path = _Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model.state_dict(),
        "state": asdict(state),
        "extra": extra or {},
    }
    if save_optimizer and optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, str(path))


class JsonlLogger:
    """Very lightweight jsonl logger (one dict per line)."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, d: Dict[str, Any]) -> None:
        d = dict(d)
        d["time"] = time.time()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False, default=_to_jsonable) + "\n")
