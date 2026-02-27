#!/usr/bin/env bash
# Fig2 recipe (MAIN) for paper repo.
# Plot-only recipe: exp91_plot_fig2.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${1:-paper_runs/fig2_main_pcam.env}"

if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  echo "Hint: copy from paper_runs/fig2_main_pcam.env.example" >&2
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

RUN91="${FIG2_RUN_NAME:-fig2_main_plot}"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT_OVERRIDE:-$OUTROOT/artifacts}"

ANALYSIS_ID="${FIG2_ANALYSIS_ID:-}"
ANALYSIS_IDS_STR="${FIG2_ANALYSIS_IDS:-}"
ANALYSIS_IDS_FILE="${FIG2_ANALYSIS_IDS_FILE:-}"
CALIB_ANALYSIS_ID="${FIG2_CALIB_ANALYSIS_ID:-}"

if [ -z "$ANALYSIS_ID" ] && [ -z "$ANALYSIS_IDS_STR" ] && [ -z "$ANALYSIS_IDS_FILE" ]; then
  echo "[ERROR] Provide one of FIG2_ANALYSIS_ID / FIG2_ANALYSIS_IDS / FIG2_ANALYSIS_IDS_FILE" >&2
  exit 2
fi

notify "🟥 Fig2 MAIN start (plot)"
log "ENV_FILE=$ENV_FILE"
log "OUTROOT=$OUTROOT"
log "RUN91=$RUN91"

CMD=(
  python scripts/run.py
  --exp exp91_plot_fig2
  --config experiments/exp91_plot_fig2/config.yaml
  --override output_root="$OUTROOT"
  --override append_timestamp=false
  --override run_name="$RUN91"
  --override artifacts_root="$ARTIFACTS_ROOT"
)

if [ -n "$ANALYSIS_ID" ]; then
  CMD+=(--override "plot.analysis_id=$ANALYSIS_ID")
fi

if [ -n "$ANALYSIS_IDS_STR" ]; then
  ANALYSIS_IDS_JSON="$(python - <<'PY' $ANALYSIS_IDS_STR
import json, sys
print(json.dumps(sys.argv[1:]))
PY
)"
  CMD+=(--override "plot.analysis_ids=$ANALYSIS_IDS_JSON")
fi

if [ -n "$ANALYSIS_IDS_FILE" ]; then
  CMD+=(--override "plot.analysis_ids_file=$ANALYSIS_IDS_FILE")
fi

if [ -n "$CALIB_ANALYSIS_ID" ]; then
  CMD+=(--override "plot.calib_analysis_id=$CALIB_ANALYSIS_ID")
fi

"${CMD[@]}"

# manifest
MANIFEST91="$OUTROOT/exp91_plot_fig2/$RUN91/runs_manifest.json"
emit_manifest_kv "$MANIFEST91" "$OUTROOT/exp91_plot_fig2/$RUN91" \
  kind=fig2_main \
  analysis_id="$ANALYSIS_ID" analysis_ids="$ANALYSIS_IDS_STR" analysis_ids_file="$ANALYSIS_IDS_FILE" \
  calib_analysis_id="$CALIB_ANALYSIS_ID" \
  plot_run="$RUN91"

notify "✅ Fig2 MAIN complete"
log "Outputs under: $OUTROOT/exp91_plot_fig2/$RUN91"

PERSIST_OUTPUTS="${PERSIST_OUTPUTS:-0}"
if [ "$PERSIST_OUTPUTS" = "1" ]; then
  need_env PERSIST_ROOT
  notify "🟦 Persist Fig2 MAIN outputs to Drive"
  bash scripts/recipes/_persist_fig2_main.sh \
    "$ENV_FILE" "$RUN91" \
    "$ANALYSIS_ID" "$ANALYSIS_IDS_STR" "$ANALYSIS_IDS_FILE" "$CALIB_ANALYSIS_ID"
fi
