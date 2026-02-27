# SSL experiments

This repository is a paper-specific codebase for experiments on retrieval instability and late-phase representation drift in pathology SSL.

## How to run

All runs go through the single entrypoint:

```bash
python scripts/run.py --exp exp20_retrieval_eval --config experiments/exp20_retrieval_eval/config.yaml
```

## Directory responsibilities

- `src/`: reusable library code (artifact I/O, IDs, metrics, model helpers)
- `experiments/`: experiment logic and paper-specific workflows (configs live here)
- `scripts/`: entrypoints and small utilities (do not put research logic here)

## Experiments policy

- Experiments **exp10+** are the current, maintained ones.

## Tests

```bash
pytest -q
```
