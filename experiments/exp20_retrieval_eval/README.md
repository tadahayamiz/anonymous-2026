# exp20_retrieval_eval

## Purpose
Compute **retrieval instability** across consecutive checkpoints within the same run (Fig1 core).

## Inputs
- pretrained checkpoints (default: `results/exp10_center_pretrain/<run_name>/ckpts/`)
- pcam_h5 subset (val split)

## Outputs
- `artifacts/eval/<eval_id>/...` (metrics, optional exemplars pointer)
- `results/exp20_retrieval_eval/<run_name>/summary.json` (includes `eval_id`)

## Run
```bash
python scripts/run.py exp=exp20_retrieval_eval
```

## Notes
`config.yaml` points to `exp10_center_pretrain` by default. Use `sweep.yaml` for multi-seed runs.
