#!/usr/bin/env bash
# Fig3 recipe (LEGACY) for paper repo.
# Runs legacy Fig3 plotting (graph/lp/exemplar based) via exp92_plot_fig3.
# This is kept to avoid breaking historical results while the paper uses the
# new k-means/ARI Fig3 pipeline.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${1:-paper_runs/fig3_legacy_pcam.env}"

if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  echo "Hint: copy from paper_runs/fig3_legacy_pcam.env.example" >&2
  exit 2
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# shellcheck disable=SC1091
source scripts/lib/common.sh

need_env VM_WORK_ROOT OUTPUT_SUBPATH
need_env GRAPH_ANALYSIS_ID

OUTROOT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
ARTIFACTS_ROOT="$OUTROOT_BASE/artifacts"

mkdir -p "$OUTROOT_BASE" "$ARTIFACTS_ROOT"

RUN92="${RUN92_OVERRIDE:-fig3_legacy_exp92}"

# Which legacy panels to plot. Keep minimal by default.
LEGACY_OUTPUTS_STR="${LEGACY_OUTPUTS:-flip,nmi}"

notify "🟥 Fig3 LEGACY start (recipe)"
log "ENV_FILE=$ENV_FILE"
log "RUN92=$RUN92"
log "GRAPH_ANALYSIS_ID=$GRAPH_ANALYSIS_ID"
log "LP_ANALYSIS_ID=${LP_ANALYSIS_ID:-}" 
log "EVAL_ID=${EVAL_ID:-}" 
log "LEGACY_OUTPUTS=$LEGACY_OUTPUTS_STR"

python scripts/run.py \
  --exp exp92_plot_fig3 \
  --config experiments/exp92_plot_fig3/config.yaml \
  --override output_root="$OUTROOT_BASE" \
  --override artifacts_root="$ARTIFACTS_ROOT" \
  --override run_name="$RUN92" \
  --override append_timestamp=false \
  --override plot.mode=legacy \
  --override plot.outputs="[$(echo "$LEGACY_OUTPUTS_STR" | awk -F',' '{for(i=1;i<=NF;i++){printf "\"%s\"%s", $i, (i<NF?",":"")}}')]" \
  --override graph_analysis_id="$GRAPH_ANALYSIS_ID" \
  ${LP_ANALYSIS_ID:+--override lp_analysis_id="$LP_ANALYSIS_ID"} \
  ${EVAL_ID:+--override eval_id="$EVAL_ID"}

notify "✅ Fig3 LEGACY done: $OUTROOT_BASE/exp92_plot_fig3/$RUN92"
