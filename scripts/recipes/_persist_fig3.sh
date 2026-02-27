#!/usr/bin/env bash
# Internal helper: persist Fig3 outputs from VM to Drive.
# Usage:
#   _persist_fig3.sh <env_file> <prefix> <seed> <split> <k>

set -euo pipefail

ENV_FILE="$1"
PREFIX="$2"
SEED="$3"
SPLIT="$4"
K="$5"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# shellcheck disable=SC1091
source scripts/lib/common.sh

need_env PERSIST_ROOT VM_WORK_ROOT OUTPUT_SUBPATH

VM_OUT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
DRIVE_OUT_BASE="$PERSIST_ROOT/$OUTPUT_SUBPATH"

RUN20="${PREFIX}_exp20_eval_seed${SEED}_${SPLIT}_k${K}"
RUN33="${PREFIX}_exp33_graph_seed${SEED}_${SPLIT}_k${K}"
RUN32="${PREFIX}_exp32_lp_seed${SEED}_${SPLIT}_k${K}"
RUN40="${PREFIX}_exp40_exemplars_seed${SEED}_${SPLIT}_k${K}"
RUN92="${PREFIX}_exp92_plot_seed${SEED}_${SPLIT}_k${K}"

mkdir -p "$DRIVE_OUT_BASE"

log "VM_OUT_BASE    =$VM_OUT_BASE"
log "DRIVE_OUT_BASE =$DRIVE_OUT_BASE"
log "RUNS           =$RUN20 / $RUN33 / $RUN32 / $RUN40 / $RUN92"

rsync_run () {
  local EXP="$1" RUN="$2"
  local SRC="$VM_OUT_BASE/$EXP/$RUN"
  local DST="$DRIVE_OUT_BASE/$EXP/$RUN"
  if [ -d "$SRC" ]; then
    mkdir -p "$DST"
    rsync -ah --info=progress2 "$SRC/" "$DST/"
  else
    echo "[SKIP] missing: $SRC" >&2
  fi
}

# per-run dirs
rsync_run "exp20_retrieval_eval" "$RUN20"
rsync_run "exp33_graph_metrics"  "$RUN33"
rsync_run "exp32_lp_metrics"     "$RUN32"
rsync_run "exp40_exemplars"      "$RUN40"
rsync_run "exp92_plot_fig3"      "$RUN92"

# canonical artifacts
if [ -d "$VM_OUT_BASE/artifacts/analysis" ]; then
  mkdir -p "$DRIVE_OUT_BASE/artifacts/analysis"
  rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/analysis/" "$DRIVE_OUT_BASE/artifacts/analysis/"
fi
if [ -d "$VM_OUT_BASE/artifacts/eval" ]; then
  mkdir -p "$DRIVE_OUT_BASE/artifacts/eval"
  rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/eval/" "$DRIVE_OUT_BASE/artifacts/eval/"
fi

log "DONE persist to $DRIVE_OUT_BASE"
