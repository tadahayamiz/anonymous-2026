#!/usr/bin/env bash
# Internal helper: persist Fig1 BUILD outputs from VM to Drive.
# Usage:
#   _persist_fig1.sh <env_file> <run20> <run21> <run22> <run90>

set -euo pipefail

ENV_FILE="$1"
RUN20="$2"
RUN21="$3"
RUN22="$4"
RUN90="$5"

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

rsync_run "exp20_retrieval_eval" "$RUN20"
rsync_run "exp21_calib_fp"      "$RUN21"
rsync_run "exp22_calib_approx"  "$RUN22"
rsync_run "exp90_plot_fig1"     "$RUN90"

# canonical artifacts (best-effort; may be large)
for sub in splits features index eval analysis; do
  if [ -d "$VM_OUT_BASE/artifacts/$sub" ]; then
    mkdir -p "$DRIVE_OUT_BASE/artifacts/$sub"
    rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/$sub/" "$DRIVE_OUT_BASE/artifacts/$sub/"
  fi
done

log "DONE persist to $DRIVE_OUT_BASE"
