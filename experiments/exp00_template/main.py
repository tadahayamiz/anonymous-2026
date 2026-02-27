"""exp00_template

Copy this directory to create a new experiment.

Rules:
* keep paper narrative / control flow here
* call `src/path_ssl_stability/...` for artifact IO, IDs, and reusable logic
"""

from __future__ import annotations


def run(cfg) -> None:
    raise RuntimeError(
        "This is a template experiment. Copy `experiments/exp00_template` to a new expXX_* "
        "directory and implement `run(cfg)` in `main.py`."
    )
