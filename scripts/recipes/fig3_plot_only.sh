#!/usr/bin/env bash
# Fig3 recipe (PLOT ONLY)
# Runs exp92_plot_fig3 only, using existing artifacts/analysis (no exp20/exp35).
# Useful for fast iterative tuning via --override ... without recomputing features/kmeans.
#
# Usage:
#   bash scripts/recipes/fig3_plot_only.sh /path/to/fig3_plot_only.env [--override ...]
#
# Env keys (from ENV_FILE):
#   VM_WORK_ROOT (required)
#   OUTPUT_SUBPATH (required)
#   KMEANS_ANALYSIS_IDS (optional CSV). If empty, uses all analysis_* under artifacts/analysis.
#   FORCE/CLEAN/PERSIST_OUTPUTS (optional; passed through to exp92 as overrides if supported)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${1:-paper_runs/fig3_plot_only.env}"
EXTRA_ARGS=("${@:2}")

if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  exit 2
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# shellcheck disable=SC1091
source scripts/lib/common.sh

# ---- csv helpers (trim whitespace; ignore empty items) ----
csv_to_list () {
  local csv="$1"
  csv="${csv//$'\n'/,}"
  csv="${csv// /}"
  local IFS=','; read -r -a _arr <<< "$csv"
  local out=()
  for x in "${_arr[@]}"; do
    x="${x//$'\r'/}"
    if [ -n "$x" ]; then out+=("$x"); fi
  done
  printf "%s\n" "${out[@]}"
}

need_env VM_WORK_ROOT OUTPUT_SUBPATH

OUTROOT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
ARTIFACTS_ROOT="$OUTROOT_BASE/artifacts"
ANA_ROOT="$ARTIFACTS_ROOT/analysis"

if [ ! -d "$ANA_ROOT" ]; then
  echo "[ERROR] missing analysis dir: $ANA_ROOT" >&2
  echo "Hint: run exp35 first (build_analysis), or sync analysis from Drive." >&2
  exit 2
fi

AIDS_CSV="${KMEANS_ANALYSIS_IDS:-}"
AIDS=()

if [ -n "$AIDS_CSV" ]; then
  while IFS= read -r x; do AIDS+=("$x"); done < <(csv_to_list "$AIDS_CSV")
else
  while IFS= read -r d; do
    AIDS+=("$(basename "$d")")
  done < <(find "$ANA_ROOT" -maxdepth 1 -mindepth 1 -type d -name "analysis_*" | sort)
fi

if [ "${#AIDS[@]}" -eq 0 ]; then
  echo "[ERROR] no analysis_id found under: $ANA_ROOT" >&2
  exit 2
fi

# Join analysis ids as CSV for run.py override
AIDS_JOINED="$(IFS=','; echo "${AIDS[*]}")"

RUN_NAME="${RUN_NAME_OVERRIDE:-fig3_plot_only}"

log "[PLOT_ONLY] ENV_FILE=$ENV_FILE"
log "[PLOT_ONLY] artifacts_root=$ARTIFACTS_ROOT"
log "[PLOT_ONLY] kmeans_analysis_ids=$AIDS_JOINED"

python scripts/run.py   --exp exp92_plot_fig3   --override output_root="$OUTROOT_BASE"   --override run_name="$RUN_NAME"   --override artifacts_root="$ARTIFACTS_ROOT"   --override kmeans_analysis_ids="$AIDS_JOINED"   "${EXTRA_ARGS[@]}"
