# exp80_plot_training_diagnostics

Diagnostic plot for training loss vs checkpoint positions.

This is intended for sanity checking (not a main paper figure):
- training loss trajectory
- where `step_*.pt` checkpoints were saved
- where plateau/early-stop was detected (`plateau.json`, if present)

## Usage

```bash
python scripts/run.py --exp exp80_plot_training_diagnostics --override run_dir=results/exp10_ssl_pretrain/<run_name>
```

Output:
- `<run_dir>/plots/training_loss_ckpts.png` (by default)
