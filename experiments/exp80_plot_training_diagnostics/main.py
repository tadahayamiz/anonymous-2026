# experiments/exp80_plot_training_diagnostics/main.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    import json

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def run(cfg: Dict[str, Any]) -> None:
    """Plot training loss with checkpoint positions.

    This is a diagnostic plot (not a main paper figure) to validate:
      - loss trajectory
      - where checkpoints were saved
      - where plateau/early-stop was detected (if plateau.json exists)

    Expected cfg keys:
      - run_dir: path to an exp10 run directory (contains log.jsonl, ckpts/)
      - out_path: optional output png path (default: <run_dir>/plots/training_loss_ckpts.png)
    """

    run_dir = Path(str(cfg["run_dir"]))

    # ---- pretrain run dir resolve ----
    if cfg["input"].get("pretrain_run_dir") is not None:
        pretrain_run_dir = Path(cfg["input"]["pretrain_run_dir"])
    else:
        pretrain_run_dir = (
            Path(cfg["input"]["pretrain_root"])
            / cfg["input"]["pretrain_exp"]
            / cfg["input"]["pretrain_run"]
        )

    log_path = pretrain_run_dir / "train_log.jsonl"
    ckpt_dir = pretrain_run_dir / "ckpts"

    rows = _read_jsonl(log_path)
    steps = [int(r.get("step")) for r in rows if "step" in r and "loss" in r]
    losses = [float(r.get("loss")) for r in rows if "step" in r and "loss" in r]

    ckpt_steps = []
    for p in sorted(ckpt_dir.glob("step_*.pt")):
        try:
            s = int(p.stem.split("_")[-1])
            ckpt_steps.append(s)
        except Exception:
            continue

    plateau_step = None
    plateau_path = run_dir / "plateau.json"
    if plateau_path.exists():
        import json

        obj = json.loads(plateau_path.read_text(encoding="utf-8"))
        plateau_step = obj.get("plateau_step")

    out_path = Path(str(cfg.get("out_path", run_dir / "plots" / "training_loss_ckpts.png")))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(steps, losses)
    for s in ckpt_steps:
        plt.axvline(x=s)
    if plateau_step is not None:
        plt.axvline(x=int(plateau_step), linestyle="--")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("Training Loss with Checkpoint Positions")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
