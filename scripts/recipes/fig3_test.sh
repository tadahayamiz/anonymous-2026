#!/usr/bin/env bash
# Fig3 recipe (TEST) for paper repo.
# This is intentionally bash-first and self-contained.
# It uses existing experiments via scripts/run.py.

set -euo pipefail

# repo root (assumes this script lives at scripts/recipes/fig3_test.sh)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# env file can be passed as first arg; default to paper_runs/fig3_test_pcam.env
ENV_FILE="${1:-paper_runs/fig3_test_pcam.env}"

if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  echo "Hint: copy from paper_runs/fig3_test_pcam.env.example" >&2
  exit 2
fi

# shellcheck disable=SC1090
set -a
source "$ENV_FILE"
set +a

# common
# shellcheck disable=SC1091
source scripts/lib/common.sh

need_env PERSIST_ROOT VM_WORK_ROOT OUTPUT_SUBPATH PCAM_DATA_ROOT PRETRAIN_PARENT_SUBPATH PRETRAIN_RUN_TEMPLATE

notify "🟥 Fig3 TEST start (recipe)"
log "ENV_FILE=$ENV_FILE"

OUTROOT="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
ARTIFACTS_ROOT="$OUTROOT/artifacts"
PRETRAIN_ROOT="$VM_WORK_ROOT/${PRETRAIN_PARENT_SUBPATH%/exp10_ssl_pretrain}"

mkdir -p "$OUTROOT" "$ARTIFACTS_ROOT"

SEED="${SEED_OVERRIDE:-0}"
SPLIT="${SPLIT_OVERRIDE:-val}"
K="${K_OVERRIDE:-20}"
RUN_NAME="$PRETRAIN_RUN_TEMPLATE"

FORCE="${FORCE:-0}"
CLEAN="${CLEAN:-1}"

log "PERSIST_ROOT   =$PERSIST_ROOT"
log "VM_WORK_ROOT   =$VM_WORK_ROOT"
log "OUTROOT        =$OUTROOT"
log "ARTIFACTS_ROOT =$ARTIFACTS_ROOT"
log "PRETRAIN_ROOT  =$PRETRAIN_ROOT"
log "RUN_NAME       =$RUN_NAME"
log "PCAM_DATA_ROOT =$PCAM_DATA_ROOT"
log "SEED           =$SEED"
log "SPLIT          =$SPLIT"
log "K              =$K"
log "FORCE          =$FORCE"
log "CLEAN          =$CLEAN"

# -----------------------------
# sync ckpts (Drive -> VM)
# -----------------------------
DRIVE_PRETRAIN_RUN_DIR="$PERSIST_ROOT/$PRETRAIN_PARENT_SUBPATH/$RUN_NAME"
VM_PRETRAIN_RUN_DIR="$VM_WORK_ROOT/$PRETRAIN_PARENT_SUBPATH/$RUN_NAME"

if [ ! -d "$DRIVE_PRETRAIN_RUN_DIR/ckpts" ]; then
  echo "[ERROR] missing ckpts on Drive: $DRIVE_PRETRAIN_RUN_DIR/ckpts" >&2
  exit 2
fi

notify "⬇️ rsync ckpts (Drive -> VM)"
mkdir -p "$VM_PRETRAIN_RUN_DIR/ckpts"
rsync_dir "$DRIVE_PRETRAIN_RUN_DIR/ckpts" "$VM_PRETRAIN_RUN_DIR/ckpts"

# -----------------------------
# clean prior fig3 run dirs
# -----------------------------
RUN20="fig3_test_exp20_eval_seed${SEED}_${SPLIT}_k${K}"
RUN33="fig3_test_exp33_graph_seed${SEED}_${SPLIT}_k${K}"
RUN32="fig3_test_exp32_lp_seed${SEED}_${SPLIT}_k${K}"
RUN40="fig3_test_exp40_exemplars_seed${SEED}_${SPLIT}_k${K}"
RUN92="fig3_test_exp92_plot_seed${SEED}_${SPLIT}_k${K}"

if [ "$CLEAN" = "1" ]; then
  notify "🧹 CLEAN=1: purge fig3 run dirs under OUTROOT (keeps artifacts/*)"
  purge_dir "$OUTROOT/exp20_retrieval_eval/$RUN20"
  purge_dir "$OUTROOT/exp33_graph_metrics/$RUN33"
  purge_dir "$OUTROOT/exp32_lp_metrics/$RUN32"
  purge_dir "$OUTROOT/exp40_exemplars/$RUN40"
  purge_dir "$OUTROOT/exp92_plot_fig3/$RUN92"
fi

# -----------------------------
# common overrides
# -----------------------------
COMMON_OVR=(
  --override output_root="$OUTROOT"
  --override artifacts_root="$ARTIFACTS_ROOT"
  --override dataset.kind=pcam_h5
  --override dataset.data_root="$PCAM_DATA_ROOT"
  --override append_timestamp=false
  --override pretrain.root="$PRETRAIN_ROOT"
  --override pretrain.exp_name=exp10_ssl_pretrain
  --override pretrain.run_name="$RUN_NAME"
  --override seed="$SEED"
  --override device=cuda
)

# -----------------------------
# exp20 (ensure eval)
# -----------------------------
SUMMARY_PATH="$OUTROOT/exp20_retrieval_eval/$RUN20/summary.json"

if [ "$FORCE" = "1" ]; then
  notify "🟧 FORCE=1: purge exp20 run_dir"
  purge_dir "$OUTROOT/exp20_retrieval_eval/$RUN20"
fi

if [ ! -f "$SUMMARY_PATH" ]; then
  notify "▶️ exp20_retrieval_eval $RUN20"
  purge_dir "$ARTIFACTS_ROOT/features"  # avoid stale feature caches in VM
  python scripts/run.py \
    --exp exp20_retrieval_eval \
    --config experiments/exp20_retrieval_eval/config.yaml \
    --override run_name="$RUN20" \
    "${COMMON_OVR[@]}" \
    --override split="$SPLIT"
fi

test -f "$SUMMARY_PATH" || (echo "[ERROR] exp20 did not produce summary.json: $SUMMARY_PATH" >&2 && exit 2)
EVAL_ID="$(resolve_eval_id_from_summary "$SUMMARY_PATH")"
log "[exp20] eval_id=$EVAL_ID"

CANON_METRICS="$ARTIFACTS_ROOT/eval/$EVAL_ID/metrics.json"
if [ ! -f "$CANON_METRICS" ]; then
  echo "[ERROR] missing canonical metrics.json: $CANON_METRICS" >&2
  exit 2
fi

# -----------------------------
# exp33 graph (real mode / Leiden)
# -----------------------------
notify "▶️ exp33_graph_metrics $RUN33 (eval_id=$EVAL_ID)"
purge_dir "$ARTIFACTS_ROOT/features"
python scripts/run.py \
  --exp exp33_graph_metrics \
  --config experiments/exp33_graph_metrics/config.yaml \
  --override run_name="$RUN33" \
  "${COMMON_OVR[@]}" \
  --override eval_id="$EVAL_ID" \
  --override run_mode=real

GRAPH_PTR="$OUTROOT/exp33_graph_metrics/$RUN33/analysis_pointer.json"
GRAPH_AID="$(resolve_analysis_id_from_pointer "$GRAPH_PTR")"
log "[exp33] analysis_id=$GRAPH_AID"

# -----------------------------
# exp32 lp (compat)
# -----------------------------
notify "▶️ exp32_lp_metrics $RUN32 (eval_id=$EVAL_ID)"
purge_dir "$ARTIFACTS_ROOT/features"
python scripts/run.py \
  --exp exp32_lp_metrics \
  --config experiments/exp32_lp_metrics/config.yaml \
  --override run_name="$RUN32" \
  "${COMMON_OVR[@]}" \
  --override eval_id="$EVAL_ID" \
  --override split="$SPLIT"

LP_PTR="$OUTROOT/exp32_lp_metrics/$RUN32/analysis_pointer.json"
LP_AID="$(resolve_analysis_id_from_pointer "$LP_PTR")"
log "[exp32] analysis_id=$LP_AID"

# -----------------------------
# exp40 exemplars (prototype gallery)
# -----------------------------
notify "▶️ exp40_exemplars $RUN40 (prototype top_m=3)"
purge_dir "$ARTIFACTS_ROOT/features"
python scripts/run.py \
  --exp exp40_exemplars \
  --config experiments/exp40_exemplars/config.yaml \
  --override run_name="$RUN40" \
  "${COMMON_OVR[@]}" \
  --override eval_id="$EVAL_ID" \
  --override split="$SPLIT" \
  --override graph_analysis_id="$GRAPH_AID" \
  --override lp_analysis_id="$LP_AID" \
  --override exemplars.mode=cluster_prototypes \
  --override exemplars.cluster_prototypes.top_m=3 \
  --override exemplars.include_unstable_queries=true \
  --override exemplars.cache_policy=refresh

# -----------------------------
# exp92 plot (prototype panels on)
# -----------------------------
notify "▶️ exp92_plot_fig3 $RUN92 (plot_prototype_gallery=true)"
python scripts/run.py \
  --exp exp92_plot_fig3 \
  --config experiments/exp92_plot_fig3/config.yaml \
  --override run_name="$RUN92" \
  "${COMMON_OVR[@]}" \
  --override eval_id="$EVAL_ID" \
  --override split="$SPLIT" \
  --override graph_analysis_id="$GRAPH_AID" \
  --override lp_analysis_id="$LP_AID" \
  --override paths.pcam_h5_dir="$PCAM_DATA_ROOT" \
  --override plot_prototype_gallery=true

# -----------------------------
# outputs + manifest
# -----------------------------
RUN92_DIR="$OUTROOT/exp92_plot_fig3/$RUN92"
log "==== OUTPUTS (exp92) ===="
find "$RUN92_DIR" -maxdepth 2 -type f \( -name "*.png" -o -name "*.pdf" -o -name "*.json" \) | sed -n '1,200p' || true

MANIFEST_PATH="$RUN92_DIR/runs_manifest.json"
emit_manifest "$MANIFEST_PATH" "$EVAL_ID" "$GRAPH_AID" "$LP_AID" "$RUN92_DIR" >/dev/null
log "manifest: $MANIFEST_PATH"

# -----------------------------
# persist outputs to Drive
# -----------------------------
notify "🟦 persist Fig3 outputs (VM -> Drive)"
DRIVE_OUT_BASE="$PERSIST_ROOT/$OUTPUT_SUBPATH"
VM_OUT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"

mkdir -p "$DRIVE_OUT_BASE"

# per-run dirs
for pair in \
  "exp20_retrieval_eval $RUN20" \
  "exp33_graph_metrics  $RUN33" \
  "exp32_lp_metrics     $RUN32" \
  "exp40_exemplars      $RUN40" \
  "exp92_plot_fig3      $RUN92"; do
  exp="${pair%% *}"; run="${pair#* }"
  src="$VM_OUT_BASE/$exp/$run"
  dst="$DRIVE_OUT_BASE/$exp/$run"
  if [ -d "$src" ]; then
    mkdir -p "$dst"
    rsync -ah --info=progress2 "$src/" "$dst/"
  fi
done

# canonical artifacts
if [ -d "$VM_OUT_BASE/artifacts/analysis" ]; then
  mkdir -p "$DRIVE_OUT_BASE/artifacts/analysis"
  rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/analysis/" "$DRIVE_OUT_BASE/artifacts/analysis/"
fi
if [ -d "$VM_OUT_BASE/artifacts/eval" ]; then
  mkdir -p "$DRIVE_OUT_BASE/artifacts/eval"
  rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/eval/" "$DRIVE_OUT_BASE/artifacts/eval/"
fi

notify "✅ Fig3 TEST complete"
log "EVAL_ID   =$EVAL_ID"
log "GRAPH_AID =$GRAPH_AID"
log "LP_AID    =$LP_AID"
log "RUNS      =$RUN20 / $RUN33 / $RUN32 / $RUN40 / $RUN92"

disk_head
