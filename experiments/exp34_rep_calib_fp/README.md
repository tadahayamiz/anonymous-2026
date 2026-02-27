# exp34_rep_calib_fp

Compute calibration baselines for Fig2 representation metrics.

This experiment pairs two exp30_rep_compute runs that differ only in feature dtype
(e.g., fp16 vs fp32) and computes:

- linear CKA between fp16 and fp32 features at identical checkpoints
- effective dimension (PR) for each dtype and the relative error

Outputs an analysis artifact that can be consumed by exp91_plot_fig2 for overlay.
