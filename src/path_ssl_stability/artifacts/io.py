# -*- coding: utf-8 -*-
# src/path_ssl_stability/io.py
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass(frozen=True)
class RunPaths:
    output_root: str
    exp_name: str
    run_name: str  # already includes timestamp

    @classmethod
    def build(
        cls,
        output_root: str,
        exp_name: str,
        run_name: str,
        *,
        add_timestamp: bool = False,
    ) -> "RunPaths":
        """
        Build RunPaths.

        - add_timestamp=False: use run_name as-is (recommended for sweep: small_seed0 etc.)
        - add_timestamp=True : prefix timestamp for backward compatibility
        """
        if add_timestamp:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            final_name = f"{stamp}_{run_name}"
        else:
            final_name = run_name
        return cls(output_root, exp_name, final_name)

    def run_dir(self) -> Path:
        return Path(self.output_root) / self.exp_name / self.run_name

    def ckpt_dir(self) -> Path:
        return self.run_dir() / "ckpts"

    def log_path(self) -> Path:
        return self.run_dir() / "train_log.jsonl"

    def config_snapshot_path(self) -> Path:
        return self.run_dir() / "config.snapshot.yaml"

    def meta_path(self) -> Path:
        return self.run_dir() / "meta.json"

    def summary_path(self) -> Path:
        return self.run_dir() / "summary.json"


def dump_yaml(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")


def dump_json(path: Path, obj: Dict[str, Any], indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=indent, ensure_ascii=False), encoding="utf-8")
