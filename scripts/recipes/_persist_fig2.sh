#!/usr/bin/env bash
# Internal helper: persist Fig2 BUILD outputs from VM to Drive.
# Usage:
#   _persist_fig2.sh <env_file> <run30> <run31> <run34> <run91> [run30_fp16] [run30_fp32]

set -euo pipefail

ENV_FILE="$1"
RUN30="$2"
RUN31="$3"
RUN34="$4"
RUN91="$5"
RUN30_FP16="${6:-}"
RUN30_FP32="${7:-}"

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

mkdir -p "$DRIVE_OUT_BASE"

log "VM_OUT_BASE    =$VM_OUT_BASE"
log "DRIVE_OUT_BASE =$DRIVE_OUT_BASE"

rsync_run () {
  local EXP="$1" RUN="$2"
  local SRC="$VM_OUT_BASE/$EXP/$RUN"
  local DST="$DRIVE_OUT_BASE/$EXP/$RUN"
  if [ -n "$RUN" ] && [ -d "$SRC" ]; then
    mkdir -p "$DST"
    rsync -ah --info=progress2 "$SRC/" "$DST/"
  else
    echo "[SKIP] missing: $SRC" >&2
  fi
}

rsync_run "exp30_rep_compute"          "$RUN30"
rsync_run "exp30_rep_compute"          "$RUN30_FP16"
rsync_run "exp30_rep_compute"          "$RUN30_FP32"
rsync_run "exp31_rep_stage_embeddings" "$RUN31"
rsync_run "exp34_rep_calib_fp"         "$RUN34"
rsync_run "exp91_plot_fig2"            "$RUN91"

# canonical artifacts (best-effort; may be large)
for sub in splits features index eval analysis; do
  if [ -d "$VM_OUT_BASE/artifacts/$sub" ]; then
    mkdir -p "$DRIVE_OUT_BASE/artifacts/$sub"
    rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/$sub/" "$DRIVE_OUT_BASE/artifacts/$sub/"
  fi
done

log "DONE persist to $DRIVE_OUT_BASE"
