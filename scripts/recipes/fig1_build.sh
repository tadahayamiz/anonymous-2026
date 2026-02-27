#!/usr/bin/env bash
# Fig1 recipe (BUILD): exp20 (+ optional exp21/exp22) -> exp90
#
# End-to-end paper-facing recipe that *creates* the required inputs for Fig1,
# then renders the figure. Merge-friendly: does not modify experiments/src/tests.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${1:-paper_runs/fig1_build_pcam.env}"
if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  echo "Hint: copy from paper_runs/fig1_build_pcam.env.example" >&2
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

TAG="${FIG1_TAG:-fig1_build}"
RUN20="${FIG1_RUN20_NAME:-${TAG}_exp20_seed${SEED}_${SPLIT}}"
RUN21="${FIG1_RUN21_NAME:-${TAG}_exp21_seed${SEED}_${SPLIT}}"
RUN22="${FIG1_RUN22_NAME:-${TAG}_exp22_seed${SEED}_${SPLIT}}"
RUN90="${FIG1_RUN90_NAME:-${TAG}_exp90_plot_seed${SEED}_${SPLIT}}"

CLEAN="${CLEAN:-1}"

notify "🟥 Fig1 BUILD start (seed=${SEED}, split=${SPLIT})"
log "ENV_FILE=$ENV_FILE"
log "OUTROOT=$OUTROOT"
log "ARTIFACTS_ROOT=$ARTIFACTS_ROOT"
log "PRETRAIN_ROOT=$PRETRAIN_ROOT"

if [ "$CLEAN" = "1" ]; then
  purge_dir "$OUTROOT/exp20_retrieval_eval/$RUN20"
  purge_dir "$OUTROOT/exp21_calib_fp/$RUN21"
  purge_dir "$OUTROOT/exp22_calib_approx/$RUN22"
  purge_dir "$OUTROOT/exp90_plot_fig1/$RUN90"
fi

COMMON_OVR=(
  --override output_root="$OUTROOT"
  --override artifacts_root="$ARTIFACTS_ROOT"
  --override dataset.kind=pcam_h5
  --override dataset.data_root="$PCAM_DATA_ROOT"
  --override append_timestamp=false
  --override pretrain.root="$PRETRAIN_ROOT"
  --override pretrain.exp_name=exp10_ssl_pretrain
  --override pretrain.run_name="$PRETRAIN_RUN_TEMPLATE"
  --override seed="$SEED"
  --override device=cuda
)

notify "▶️ exp20_retrieval_eval $RUN20"
python scripts/run.py \
  --exp exp20_retrieval_eval \
  --config experiments/exp20_retrieval_eval/config.yaml \
  --override run_name="$RUN20" \
  "${COMMON_OVR[@]}" \
  --override retrieval.split="$SPLIT"

RUN_FP_CALIB="${FIG1_ENABLE_FP_CALIB:-0}"
if [ "$RUN_FP_CALIB" = "1" ]; then
  notify "▶️ exp21_calib_fp $RUN21"
  python scripts/run.py \
    --exp exp21_calib_fp \
    --config experiments/exp21_calib_fp/config.yaml \
    --override run_name="$RUN21" \
    "${COMMON_OVR[@]}" \
    --override split="$SPLIT"
else
  log "[SKIP] FIG1_ENABLE_FP_CALIB!=1"
fi

RUN_APPROX_CALIB="${FIG1_ENABLE_APPROX_CALIB:-0}"
if [ "$RUN_APPROX_CALIB" = "1" ]; then
  notify "▶️ exp22_calib_approx $RUN22"
  python scripts/run.py \
    --exp exp22_calib_approx \
    --config experiments/exp22_calib_approx/config.yaml \
    --override run_name="$RUN22" \
    "${COMMON_OVR[@]}" \
    --override split="$SPLIT"
else
  log "[SKIP] FIG1_ENABLE_APPROX_CALIB!=1"
fi

notify "▶️ exp90_plot_fig1 $RUN90"

DRIFT_ROOT="$OUTROOT/exp20_retrieval_eval"
DRIFT_RUNS_STR="$RUN20"
FP_ROOT="$OUTROOT/exp21_calib_fp"
FP_RUNS_STR=""
APPROX_ROOT="$OUTROOT/exp22_calib_approx"
APPROX_RUNS_STR=""

if [ "$RUN_FP_CALIB" = "1" ]; then FP_RUNS_STR="$RUN21"; fi
if [ "$RUN_APPROX_CALIB" = "1" ]; then APPROX_RUNS_STR="$RUN22"; fi

export DRIFT_ROOT DRIFT_RUNS_STR FP_ROOT FP_RUNS_STR APPROX_ROOT APPROX_RUNS_STR

GROUPS_JSON="$(python - <<'PY'
import json, os

def split(s):
  return [x for x in (s or '').split() if x]

groups=[{
  'label':'drift',
  'input_root': os.environ['DRIFT_ROOT'],
  'input_runs': split(os.environ.get('DRIFT_RUNS_STR','')),
  'show_seeds': True,
  'show_band': True,
}]

fp_runs=split(os.environ.get('FP_RUNS_STR',''))
if fp_runs:
  groups.append({
    'label':'fp16_vs_fp32',
    'input_root': os.environ['FP_ROOT'],
    'input_runs': fp_runs,
    'show_seeds': False,
    'show_band': False,
  })

approx_runs=split(os.environ.get('APPROX_RUNS_STR',''))
if approx_runs:
  groups.append({
    'label':'approx_search',
    'input_root': os.environ['APPROX_ROOT'],
    'input_runs': approx_runs,
    'show_seeds': False,
    'show_band': False,
  })

print(json.dumps(groups))
PY
)"

python scripts/run.py \
  --exp exp90_plot_fig1 \
  --config experiments/exp90_plot_fig1/config.yaml \
  --override output_root="$OUTROOT" \
  --override artifacts_root="$ARTIFACTS_ROOT" \
  --override append_timestamp=false \
  --override run_name="$RUN90" \
  --override "plot.groups=$GROUPS_JSON"

# manifest (paper-facing provenance)
SUMMARY20="$OUTROOT/exp20_retrieval_eval/$RUN20/summary.json"
EVAL_ID="$(resolve_eval_id_from_summary "$SUMMARY20")"
MANIFEST90="$OUTROOT/exp90_plot_fig1/$RUN90/runs_manifest.json"
emit_manifest_kv "$MANIFEST90" "$OUTROOT/exp90_plot_fig1/$RUN90" \
  kind=fig1_build seed="$SEED" split="$SPLIT" \
  drift_run="$RUN20" drift_eval_id="$EVAL_ID" \
  fp_calib_run="$FP_RUNS_STR" approx_calib_run="$APPROX_RUNS_STR" \
  plot_run="$RUN90"

notify "✅ Fig1 BUILD complete"
log "Drift run: $OUTROOT/exp20_retrieval_eval/$RUN20"
log "Plot run : $OUTROOT/exp90_plot_fig1/$RUN90"

PERSIST_OUTPUTS="${PERSIST_OUTPUTS:-0}"
if [ "$PERSIST_OUTPUTS" = "1" ]; then
  need_env PERSIST_ROOT
  notify "🟦 Persist Fig1 BUILD outputs to Drive"
  bash scripts/recipes/_persist_fig1.sh "$ENV_FILE" "$RUN20" "$FP_RUNS_STR" "$APPROX_RUNS_STR" "$RUN90"
fi
