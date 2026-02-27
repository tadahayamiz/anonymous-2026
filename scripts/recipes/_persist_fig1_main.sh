#!/usr/bin/env bash
# Persist Fig1 MAIN outputs (plot-only) to Drive.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="$1"
RUN90="$2"

# Optional inputs to persist (root + space-separated run_name list)
DRIFT_ROOT_IN="${3:-}"
DRIFT_RUNS_STR_IN="${4:-}"
FP_ROOT_IN="${5:-}"
FP_RUNS_STR_IN="${6:-}"
APPROX_ROOT_IN="${7:-}"
APPROX_RUNS_STR_IN="${8:-}"

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# shellcheck disable=SC1091
source scripts/lib/common.sh

need_env PERSIST_ROOT VM_WORK_ROOT OUTPUT_SUBPATH

VM_OUT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
DRIVE_OUT_BASE="$PERSIST_ROOT/$OUTPUT_SUBPATH"

SRC="$VM_OUT_BASE/exp90_plot_fig1/$RUN90"
DST="$DRIVE_OUT_BASE/exp90_plot_fig1/$RUN90"

log "Persist Fig1 MAIN: $SRC -> $DST"
mkdir -p "$DST"
rsync -ah --info=progress2 "$SRC/" "$DST/"

sync_runs_under_root () {
  local label="$1" root="$2" runs_str="$3"
  if [ -z "$root" ] || [ -z "$runs_str" ]; then
    return 0
  fi

  # Only persist if the root exists on VM.
  if [ ! -d "$root" ]; then
    log "[SKIP] $label root not found on VM: $root"
    return 0
  fi

  local runs
  # shellcheck disable=SC2206
  runs=($runs_str)
  for run in "${runs[@]}"; do
    local src_dir="$root/$run"
    if [ ! -d "$src_dir" ]; then
      log "[SKIP] missing $label run_dir: $src_dir"
      continue
    fi

    # Map to Drive path.
    # If the root is under VM_OUT_BASE, preserve the relative path.
    local dst_dir
    if [[ "$src_dir" == "$VM_OUT_BASE"/* ]]; then
      local rel="${src_dir#"$VM_OUT_BASE/"}"
      dst_dir="$DRIVE_OUT_BASE/$rel"
    else
      # External root: keep under a dedicated folder to avoid collisions.
      local safe_root
      safe_root="$(python - <<'PY' "$root"
import re,sys
s=sys.argv[1]
s=re.sub(r'[^A-Za-z0-9._-]+','_',s).strip('_')
print(s[-120:])
PY
)"
      dst_dir="$DRIVE_OUT_BASE/_inputs/$label/$safe_root/$run"
    fi

    log "Persist $label input: $src_dir -> $dst_dir"
    mkdir -p "$dst_dir"
    rsync -ah --info=progress2 "$src_dir/" "$dst_dir/"
  done
}

# Persist upstream run dirs used for plotting (best-effort)
sync_runs_under_root "drift"  "$DRIFT_ROOT_IN"  "$DRIFT_RUNS_STR_IN"
sync_runs_under_root "fp"     "$FP_ROOT_IN"     "$FP_RUNS_STR_IN"
sync_runs_under_root "approx" "$APPROX_ROOT_IN" "$APPROX_RUNS_STR_IN"

# Persist canonical artifacts (best-effort). Keep it narrow to reduce size.
if [ -d "$VM_OUT_BASE/artifacts/eval" ]; then
  log "Persist artifacts/eval"
  mkdir -p "$DRIVE_OUT_BASE/artifacts/eval"
  rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/eval/" "$DRIVE_OUT_BASE/artifacts/eval/" || true
fi
if [ -d "$VM_OUT_BASE/artifacts/analysis" ]; then
  log "Persist artifacts/analysis"
  mkdir -p "$DRIVE_OUT_BASE/artifacts/analysis"
  rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/analysis/" "$DRIVE_OUT_BASE/artifacts/analysis/" || true
fi

log "DONE persist Fig1 MAIN"
