# exp00_template

Template experiment directory.

## What to edit

* `config.yaml`: single-run defaults for local execution.
* `sweep.yaml`: variants for scaling up.
* `main.py`: implement the experiment logic.

## Rules

* Experiment logic lives here.
* Artifact paths and IDs must be created via `src/path_ssl_stability/...`.
* Plot-only experiments must not recompute artifacts.
