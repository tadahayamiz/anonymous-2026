#!/usr/bin/env bash
# Fig1 recipe (MAIN) for paper repo.
# Plot-only recipe: exp90_plot_fig1.
# By default plots drift runs. Optional overlays for fp16_vs_fp32 and approx_search.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${1:-paper_runs/fig1_main_pcam.env}"

if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  echo "Hint: copy from paper_runs/fig1_main_pcam.env.example" >&2
  exit 2
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# shellcheck disable=SC1091
source scripts/lib/common.sh

need_env VM_WORK_ROOT OUTPUT_SUBPATH

OUTROOT="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
mkdir -p "$OUTROOT"

SPLIT="${SPLIT_OVERRIDE:-val}"
RUN90="${FIG1_RUN_NAME:-fig1_main_plot_${SPLIT}}"

# Drift inputs
DRIFT_ROOT="${FIG1_DRIFT_ROOT:-$OUTROOT/exp20_retrieval_eval}"
DRIFT_RUNS_STR="${FIG1_DRIFT_RUNS:-}"
if [ -z "$DRIFT_RUNS_STR" ]; then
  echo "[ERROR] FIG1_DRIFT_RUNS is empty. Provide run_name(s) under $DRIFT_ROOT" >&2
  exit 2
fi

# Optional overlays
FP_ROOT="${FIG1_FP_ROOT:-$OUTROOT/exp21_calib_fp}"
FP_RUNS_STR="${FIG1_FP_RUNS:-}"

APPROX_ROOT="${FIG1_APPROX_ROOT:-$OUTROOT/exp22_calib_approx}"
APPROX_RUNS_STR="${FIG1_APPROX_RUNS:-}"

export DRIFT_ROOT
export DRIFT_RUNS_STR
export FP_ROOT
export FP_RUNS_STR
export APPROX_ROOT
export APPROX_RUNS_STR

# Build JSON lists using Python (safe quoting)
DRIFT_RUNS_JSON="$(python - <<'PY' $DRIFT_RUNS_STR
import json, sys
runs=sys.argv[1:]
print(json.dumps(runs))
PY
)"

GROUPS_JSON=""
if [ -n "$FP_RUNS_STR" ] || [ -n "$APPROX_RUNS_STR" ]; then
  GROUPS_JSON="$(python - <<'PY'
import json, os

def split(s):
  return [x for x in s.split() if x]

drift_root=os.environ.get('DRIFT_ROOT','')
fp_root=os.environ.get('FP_ROOT','')
approx_root=os.environ.get('APPROX_ROOT','')

drift_runs=split(os.environ.get('DRIFT_RUNS_STR',''))
fp_runs=split(os.environ.get('FP_RUNS_STR',''))
approx_runs=split(os.environ.get('APPROX_RUNS_STR',''))

groups=[{
  'label':'drift',
  'input_root': drift_root,
  'input_runs': drift_runs,
  'show_seeds': True,
  'show_band': True,
}]
if fp_runs:
  groups.append({
    'label':'fp16_vs_fp32',
    'input_root': fp_root,
    'input_runs': fp_runs,
    'show_seeds': False,
    'show_band': False,
  })
if approx_runs:
  groups.append({
    'label':'approx_search',
    'input_root': approx_root,
    'input_runs': approx_runs,
    'show_seeds': False,
    'show_band': False,
  })
print(json.dumps(groups))
PY
)"
fi

notify "🟥 Fig1 MAIN start (plot)"
log "ENV_FILE=$ENV_FILE"
log "OUTROOT=$OUTROOT"
log "RUN90=$RUN90"
log "DRIFT_ROOT=$DRIFT_ROOT"
log "DRIFT_RUNS=$DRIFT_RUNS_STR"

CMD=(
  python scripts/run.py
  --exp exp90_plot_fig1
  --config experiments/exp90_plot_fig1/config.yaml
  --override output_root="$OUTROOT"
  --override append_timestamp=false
  --override run_name="$RUN90"
)

if [ -n "$GROUPS_JSON" ]; then
  # overlay mode (plot.groups)
  CMD+=(
    --override "plot.groups=$GROUPS_JSON"
  )
else
  # single-condition mode
  CMD+=(
    --override "input_root=$DRIFT_ROOT"
    --override "input_runs=$DRIFT_RUNS_JSON"
  )
fi

"${CMD[@]}"

# manifest
MANIFEST90="$OUTROOT/exp90_plot_fig1/$RUN90/runs_manifest.json"
emit_manifest_kv "$MANIFEST90" "$OUTROOT/exp90_plot_fig1/$RUN90" \
  kind=fig1_main split="$SPLIT" \
  drift_root="$DRIFT_ROOT" drift_runs="$DRIFT_RUNS_STR" \
  fp_root="$FP_ROOT" fp_runs="$FP_RUNS_STR" \
  approx_root="$APPROX_ROOT" approx_runs="$APPROX_RUNS_STR" \
  plot_run="$RUN90"

notify "✅ Fig1 MAIN complete"
log "Outputs under: $OUTROOT/exp90_plot_fig1/$RUN90"

PERSIST_OUTPUTS="${PERSIST_OUTPUTS:-0}"
if [ "$PERSIST_OUTPUTS" = "1" ]; then
  need_env PERSIST_ROOT
  notify "🟦 Persist Fig1 MAIN outputs to Drive"
  bash scripts/recipes/_persist_fig1_main.sh \
    "$ENV_FILE" "$RUN90" \
    "$DRIFT_ROOT" "$DRIFT_RUNS_STR" \
    "$FP_ROOT" "$FP_RUNS_STR" \
    "$APPROX_ROOT" "$APPROX_RUNS_STR"
fi
