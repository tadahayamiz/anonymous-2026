# exp90_plot_fig1

## Purpose
Plot-only: generate Fig1 from artifacts and write figures under `results/`.

## Inputs
- `eval_id` (from exp20 summary)

## Outputs
- figure files under `results/exp90_plot_fig1/...`

## Run
```bash
python scripts/run.py exp=exp90_plot_fig1
```

## Notes
Plot experiments must not perform heavy computation; they only read artifacts.
