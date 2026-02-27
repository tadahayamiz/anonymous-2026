#!/usr/bin/env bash
# Fig2 recipe (BUILD): exp30 -> exp31 (+ optional exp34) -> exp91
#
# End-to-end paper-facing recipe that produces analysis_id and renders Fig2.
# Merge-friendly: does not modify experiments/src/tests.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${1:-paper_runs/fig2_build_pcam.env}"
if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  echo "Hint: copy from paper_runs/fig2_build_pcam.env.example" >&2
  exit 2
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# shellcheck disable=SC1091
source scripts/lib/common.sh

need_env VM_WORK_ROOT OUTPUT_SUBPATH PCAM_DATA_ROOT PRETRAIN_PARENT_SUBPATH PRETRAIN_RUN_TEMPLATE

OUTROOT="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
ARTIFACTS_ROOT="$OUTROOT/artifacts"
PRETRAIN_ROOT="$VM_WORK_ROOT/${PRETRAIN_PARENT_SUBPATH%/exp10_ssl_pretrain}"
mkdir -p "$OUTROOT" "$ARTIFACTS_ROOT"

SPLIT="${SPLIT_OVERRIDE:-val}"
SEED="${SEED_OVERRIDE:-0}"

TAG="${FIG2_TAG:-fig2_build}"
RUN30="${FIG2_RUN30_NAME:-${TAG}_exp30_seed${SEED}_${SPLIT}}"
RUN31="${FIG2_RUN31_NAME:-${TAG}_exp31_seed${SEED}_${SPLIT}}"
RUN34="${FIG2_RUN34_NAME:-${TAG}_exp34_calib_seed${SEED}_${SPLIT}}"
RUN91="${FIG2_RUN91_NAME:-${TAG}_exp91_plot_seed${SEED}_${SPLIT}}"

CLEAN="${CLEAN:-1}"

notify "🟦 Fig2 BUILD start (seed=${SEED}, split=${SPLIT})"
log "ENV_FILE=$ENV_FILE"
log "OUTROOT=$OUTROOT"
log "ARTIFACTS_ROOT=$ARTIFACTS_ROOT"
log "PRETRAIN_ROOT=$PRETRAIN_ROOT"

if [ "$CLEAN" = "1" ]; then
  purge_dir "$OUTROOT/exp30_rep_compute/$RUN30"
  purge_dir "$OUTROOT/exp31_rep_stage_embeddings/$RUN31"
  purge_dir "$OUTROOT/exp34_rep_calib_fp/$RUN34"
  purge_dir "$OUTROOT/exp91_plot_fig2/$RUN91"
fi

COMMON_PRETRAIN_OVR=(
  --override pretrain.root="$PRETRAIN_ROOT"
  --override pretrain.exp_name=exp10_ssl_pretrain
  --override pretrain.run_name="$PRETRAIN_RUN_TEMPLATE"
)

DTYPE30="${FIG2_EMB_DTYPE:-fp16}"
notify "▶️ exp30_rep_compute $RUN30 (dtype=$DTYPE30)"
python scripts/run.py \
  --exp exp30_rep_compute \
  --config experiments/exp30_rep_compute/config.yaml \
  --override output_root="$OUTROOT" \
  --override artifacts_root="$ARTIFACTS_ROOT" \
  --override append_timestamp=false \
  --override run_name="$RUN30" \
  --override dataset.kind=pcam_h5 \
  --override dataset.data_root="$PCAM_DATA_ROOT" \
  --override dataset.splits="[$SPLIT]" \
  --override embedding.dtype="$DTYPE30" \
  --override seed="$SEED" \
  --override device=cuda \
  "${COMMON_PRETRAIN_OVR[@]}"

notify "▶️ exp31_rep_stage_embeddings $RUN31"
python scripts/run.py \
  --exp exp31_rep_stage_embeddings \
  --config experiments/exp31_rep_stage_embeddings/config.yaml \
  --override output_root="$OUTROOT" \
  --override artifacts_root="$ARTIFACTS_ROOT" \
  --override append_timestamp=false \
  --override run_name="$RUN31" \
  --override analysis.upstream_exp30.run_dir="$OUTROOT/exp30_rep_compute/$RUN30" \
  --override seed="$SEED"

PTR31="$OUTROOT/exp31_rep_stage_embeddings/$RUN31/analysis_pointer.json"
ANA_ID="$(resolve_analysis_id_from_pointer "$PTR31")"
log "[exp31] resolved analysis_id=$ANA_ID"

RUN_CALIB_FP="${FIG2_ENABLE_FP_CALIB:-0}"
CALIB_AID=""
RUN30_FP16=""
RUN30_FP32=""
if [ "$RUN_CALIB_FP" = "1" ]; then
  RUN30_FP16="${FIG2_RUN30_FP16_NAME:-${TAG}_exp30_fp16_seed${SEED}_${SPLIT}}"
  RUN30_FP32="${FIG2_RUN30_FP32_NAME:-${TAG}_exp30_fp32_seed${SEED}_${SPLIT}}"

  notify "▶️ exp30_rep_compute $RUN30_FP16 (calib fp16)"
  python scripts/run.py \
    --exp exp30_rep_compute \
    --config experiments/exp30_rep_compute/config.yaml \
    --override output_root="$OUTROOT" \
    --override artifacts_root="$ARTIFACTS_ROOT" \
    --override append_timestamp=false \
    --override run_name="$RUN30_FP16" \
    --override dataset.kind=pcam_h5 \
    --override dataset.data_root="$PCAM_DATA_ROOT" \
    --override dataset.splits="[$SPLIT]" \
    --override embedding.dtype=fp16 \
    --override seed="$SEED" \
    --override device=cuda \
    "${COMMON_PRETRAIN_OVR[@]}"

  notify "▶️ exp30_rep_compute $RUN30_FP32 (calib fp32)"
  python scripts/run.py \
    --exp exp30_rep_compute \
    --config experiments/exp30_rep_compute/config.yaml \
    --override output_root="$OUTROOT" \
    --override artifacts_root="$ARTIFACTS_ROOT" \
    --override append_timestamp=false \
    --override run_name="$RUN30_FP32" \
    --override dataset.kind=pcam_h5 \
    --override dataset.data_root="$PCAM_DATA_ROOT" \
    --override dataset.splits="[$SPLIT]" \
    --override embedding.dtype=fp32 \
    --override seed="$SEED" \
    --override device=cuda \
    "${COMMON_PRETRAIN_OVR[@]}"

  notify "▶️ exp34_rep_calib_fp $RUN34"
  python scripts/run.py \
    --exp exp34_rep_calib_fp \
    --config experiments/exp34_rep_calib_fp/config.yaml \
    --override output_root="$OUTROOT" \
    --override append_timestamp=false \
    --override run_name="$RUN34" \
    --override calib.upstream_exp30_fp16.run_dir="$OUTROOT/exp30_rep_compute/$RUN30_FP16" \
    --override calib.upstream_exp30_fp32.run_dir="$OUTROOT/exp30_rep_compute/$RUN30_FP32"

  PTR34="$OUTROOT/exp34_rep_calib_fp/$RUN34/analysis_pointer.json"
  if [ -f "$PTR34" ]; then
    CALIB_AID="$(resolve_analysis_id_from_pointer "$PTR34")"
    log "[exp34] resolved calib_analysis_id=$CALIB_AID"
  else
    log "[WARN] exp34 analysis_pointer.json not found: $PTR34"
  fi
else
  log "[SKIP] FIG2_ENABLE_FP_CALIB!=1"
fi

notify "▶️ exp91_plot_fig2 $RUN91"
CMD=(
  python scripts/run.py
  --exp exp91_plot_fig2
  --config experiments/exp91_plot_fig2/config.yaml
  --override output_root="$OUTROOT"
  --override artifacts_root="$ARTIFACTS_ROOT"
  --override append_timestamp=false
  --override run_name="$RUN91"
  --override plot.analysis_id="$ANA_ID"
)
if [ -n "$CALIB_AID" ]; then
  CMD+=( --override plot.calib_analysis_id="$CALIB_AID" )
fi
"${CMD[@]}"

# manifest (paper-facing provenance)
MANIFEST91="$OUTROOT/exp91_plot_fig2/$RUN91/runs_manifest.json"
emit_manifest_kv "$MANIFEST91" "$OUTROOT/exp91_plot_fig2/$RUN91" \
  kind=fig2_build seed="$SEED" split="$SPLIT" \
  exp30_run="$RUN30" exp31_run="$RUN31" analysis_id="$ANA_ID" \
  fp_calib_enabled="$RUN_CALIB_FP" exp34_run="$RUN34" calib_analysis_id="$CALIB_AID" \
  exp30_fp16_run="$RUN30_FP16" exp30_fp32_run="$RUN30_FP32" \
  plot_run="$RUN91"

notify "✅ Fig2 BUILD complete"
log "Analysis run: $OUTROOT/exp31_rep_stage_embeddings/$RUN31 (analysis_id=$ANA_ID)"
log "Plot run    : $OUTROOT/exp91_plot_fig2/$RUN91"

PERSIST_OUTPUTS="${PERSIST_OUTPUTS:-0}"
if [ "$PERSIST_OUTPUTS" = "1" ]; then
  need_env PERSIST_ROOT
  notify "🟦 Persist Fig2 BUILD outputs to Drive"
  bash scripts/recipes/_persist_fig2.sh "$ENV_FILE" "$RUN30" "$RUN31" "$RUN34" "$RUN91" "$RUN30_FP16" "$RUN30_FP32"
fi
