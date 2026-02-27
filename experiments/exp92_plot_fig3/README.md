# exp92_plot_fig3

## Purpose
Plot-only: generate Fig3 from exemplars and write figures under `results/`.

## Inputs
- `graph_analysis_id` (from exp33 `graph_metrics.json`; required for Fig3 A/B and prototype turnover distribution)
- `lp_analysis_id` (from exp32; required for decoupling panel)
- `eval_id` (from exp20; only required if `plot_exemplars=true`)

## Outputs
- figure files under `results/exp92_plot_fig3/...`

## Run
```bash
python scripts/run.py exp=exp92_plot_fig3
```
