# exp30_rep_compute

## Purpose
Extract and cache **stage-wise embeddings** as deterministic *features* artifacts.

This experiment produces features only (no CKA/ED computation).

## Inputs
- pretrained checkpoints (default: `results/exp10_center_pretrain/.../ckpts/`)
- dataset + split spec (pcam_h5 etc.)

## Outputs
- `artifacts/features/<feat_id>/{split}.pt` for each (ckpt, stage, split)
- `results/exp30_rep_compute/<run_name>/summary.json` (lists extracted feat_ids)

## Run
```bash
python scripts/run.py exp=exp30_rep_compute
```

## Notes
Fig2 metric computation is done in **exp31_rep_stage_embeddings** (analysis only).
