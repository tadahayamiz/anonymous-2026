# exp81_plot_loss_window

Small helper plot for Fig1 (supplementary / inset):

- plot training loss trajectories (thin per-seed)
- plot an aggregate trajectory (mean across seeds)
- highlight a *late-phase* window (vertical lines or a shaded band)

This experiment is intentionally lightweight and **does not** depend on any
artifacts chain. It only reads `train_log.jsonl` from one or more pretrain
run directories.

## Usage

```bash
python scripts/run.py --exp exp81_plot_loss_window \
  --override input_root=results/exp10_ssl_pretrain \
  --override 'input_runs=[large_scratch_seed0,large_scratch_seed1,large_scratch_seed2,large_scratch_seed3,large_scratch_seed4]' \
  --override plot.window.start_step=384 \
  --override plot.window.end_step=512
```

Output:
- `<output_root>/exp81_plot_loss_window/<run_name>/plots/loss_window.png`
