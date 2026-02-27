# exp31_rep_stage_embeddings

## Purpose
Compute **representation drift** statistics (CKA / effective dimension) from cached *features*.

This experiment consumes feat_ids (typically produced by `exp30_rep_compute`) and produces analysis tables.

## Inputs
- `artifacts/features/<feat_id>/{split}.pt` (stage-wise features)
- Either:
  - `analysis.upstream_exp30` (recommended): points to an exp30 run directory; exp31 derives `analysis.runs` from its `summary.json`.
  - `analysis.runs`: explicit list of feat_ids per ckpt / layer (manual / advanced use)

## Outputs
- `artifacts/analysis/<analysis_id>/tables/*.csv`
- `results/exp31_rep_stage_embeddings/<run_name>/analysis_pointer.json` (includes `analysis_id`)

## Run
```bash
python scripts/run.py exp=exp31_rep_stage_embeddings
```

## Notes
Plotting for Fig2 is done in `exp91_plot_fig2` (plot-only), consuming `analysis_id`.
