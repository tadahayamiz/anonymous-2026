# exp91_plot_fig2

## Purpose
Plot-only: generate Fig2 from analysis artifacts and write figures under `results/`.

## Inputs
- `plot.analysis_id` (single) or `plot.analysis_ids` / `plot.analysis_ids_file` (multi)
- Optional: `plot.calib_analysis_id` (from exp34; fp16↔fp32 calibration summary)

## Outputs
- figure files under `.../exp91_plot_fig2/<run_name>/figs/`
- Filenames are prefixed by `plot.out_prefix` (default: `fig2`)

## Legend control (overlay_lines)
To avoid legend explosion when overlaying many seeds, use `plot.legend_policy`:
- `full`: label every (seed, stage) line (default)
- `none`: no legend
- `calib_only`: only show calibration legend entry
- `stages_only`: show stage names only

## Plans
Convenience configs live in `plans/`:
- `fig2a_stagewise.yaml`
- `fig2b_stage4_overlay_calib.yaml`
- `fig2c_stage4_ed_overlay.yaml`

## Run
```bash
python scripts/run.py exp=exp91_plot_fig2
```
