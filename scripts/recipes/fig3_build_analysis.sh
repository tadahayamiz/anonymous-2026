#!/usr/bin/env bash
# Fig3 recipe (BUILD-ANALYSIS): exp20 -> exp35 only.
#
# Purpose:
#   Produce k-means/ARI analysis artifacts (analysis_id) for one or more seeds,
#   without running exp92 plotting.
#
# Recommended streaming usage:
#   1) Run this script for all seeds (SEEDS=0,1,2,3,4) on VM.
#   2) Optionally persist ONLY analysis/eval (no features) to Drive.
#   3) Optionally purge artifacts/features after each seed to save VM disk.
#   4) Finally run scripts/recipes/fig3_plot_only.sh to render figures.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${1:-paper_runs/fig3_main_pcam.env}"

if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] env file not found: $ENV_FILE" >&2
  echo "Hint: copy from paper_runs/fig3_main_pcam.env.example" >&2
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
  csv="${csv// /}"   # remove spaces
  local IFS=','; read -r -a _arr <<< "$csv"
  local out=()
  for x in "${_arr[@]}"; do
    x="${x//$'\r'/}"
    if [ -n "$x" ]; then out+=("$x"); fi
  done
  printf "%s\n" "${out[@]}"
}

csv_to_yaml_list () {
  # Convert CSV like "10,20" to YAML list like "[10, 20]"
  local csv="$1"
  local items=()
  while IFS= read -r x; do
    items+=("$x")
  done < <(csv_to_list "$csv")
  local out="["
  local first=1
  for x in "${items[@]}"; do
    if [ "$first" -eq 1 ]; then
      out="$out$x"
      first=0
    else
      out="$out, $x"
    fi
  done
  out="$out]"
  echo "$out"
}

# NOTE: Drive fallback for ckpts is intentionally DISABLED.
# We require VM-local ckpts via PRETRAIN_CKPT_ROOT to avoid slow/opaque Drive reads.
# PERSIST_ROOT is only required when we explicitly persist outputs.
need_env VM_WORK_ROOT OUTPUT_SUBPATH PCAM_DATA_ROOT PRETRAIN_PARENT_SUBPATH PRETRAIN_RUN_TEMPLATE PRETRAIN_CKPT_ROOT

# Persist policy (read early for env validation logic)
PERSIST="${PERSIST_OUTPUTS:-0}"

if [ "$PERSIST" = "1" ]; then
  need_env PERSIST_ROOT
fi

SEEDS_STR="${SEEDS:-0}"
readarray -t SEED_LIST < <(csv_to_list "$SEEDS_STR")
if [ "${#SEED_LIST[@]}" -eq 0 ]; then
  echo "[ERROR] SEEDS is empty after parsing: $SEEDS_STR" >&2
  exit 2
fi

SPLIT="${SPLIT_OVERRIDE:-val}"

# Fig3 k-means params
KS="${KS_OVERRIDE:-8,16,32}"
REP_K="${REPRESENTATIVE_K_OVERRIDE:-16}"
FLOOR_R="${FLOOR_R_OVERRIDE:-5}"
FORCE="${FORCE:-0}"
CLEAN="${CLEAN:-1}"

# Persist policy: build-analysis should NEVER persist features.
# If PERSIST_OUTPUTS=1, we persist only exp20/exp35 run dirs + artifacts/{analysis,eval}.
# (PERSIST was already read above for env-validation)

# Streaming helper: optionally purge artifacts/features after each seed.
PURGE_FEATURES="${PURGE_FEATURES_AFTER_SEED:-0}"

notify "🟥 Fig3 BUILD-ANALYSIS start (recipe)"
log "ENV_FILE=$ENV_FILE"
log "SEEDS=$SEEDS_STR"
log "SPLIT=$SPLIT"
log "KS=$KS (rep_K=$REP_K floor_R=$FLOOR_R)"
log "FORCE=$FORCE CLEAN=$CLEAN PERSIST_OUTPUTS=$PERSIST PURGE_FEATURES_AFTER_SEED=$PURGE_FEATURES"

auto_run_name () {
  local seed="$1" tpl="$2"
  if [[ "$tpl" == *"{seed}"* ]]; then
    echo "${tpl//\{seed\}/$seed}"
  else
    echo "$tpl"
  fi
}

OUTROOT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
ARTIFACTS_ROOT="$OUTROOT_BASE/artifacts"

# Where exp10_ssl_pretrain lives.
# PRETRAIN_CKPT_ROOT must point to the exp10_ssl_pretrain directory on VM, e.g.
#   PRETRAIN_CKPT_ROOT=${VAR_NAME}
case "$PRETRAIN_CKPT_ROOT" in
  */exp10_ssl_pretrain) : ;;
  *)
    echo "[ERROR] PRETRAIN_CKPT_ROOT must end with /exp10_ssl_pretrain: $PRETRAIN_CKPT_ROOT" >&2
    exit 2
    ;;
esac
PRETRAIN_ROOT="${PRETRAIN_CKPT_ROOT%/exp10_ssl_pretrain}"

mkdir -p "$OUTROOT_BASE" "$ARTIFACTS_ROOT"
disk_head

for SEED in "${SEED_LIST[@]}"; do
  RUN_NAME="$(auto_run_name "$SEED" "$PRETRAIN_RUN_TEMPLATE")"

  notify "🟧 Fig3 BUILD-ANALYSIS seed=$SEED run=$RUN_NAME"

  # Use VM-local ckpts ONLY (no Drive fallback)
  VM_PRETRAIN_RUN_DIR="$PRETRAIN_CKPT_ROOT/$RUN_NAME"
  if [ ! -d "$VM_PRETRAIN_RUN_DIR/ckpts" ]; then
    echo "[ERROR] missing ckpts on VM: $VM_PRETRAIN_RUN_DIR/ckpts" >&2
    echo "[HINT] Drive fallback is disabled. Ensure PRETRAIN_CKPT_ROOT is correct and contains the run." >&2
    exit 2
  fi

  RUN20="fig3_analysis_exp20_eval_seed${SEED}_${SPLIT}"
  RUN35="fig3_analysis_exp35_kmeans_seed${SEED}_${SPLIT}"

  if [ "$CLEAN" = "1" ]; then
    notify "🧹 CLEAN=1: purge fig3 run dirs under OUTROOT (keeps artifacts/*) seed=$SEED"
    purge_dir "$OUTROOT_BASE/exp20_retrieval_eval/$RUN20"
    purge_dir "$OUTROOT_BASE/exp35_kmeans_partition_metrics/$RUN35"
  fi

  COMMON_OVR=(
    --override output_root="$OUTROOT_BASE"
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

  SUMMARY_PATH="$OUTROOT_BASE/exp20_retrieval_eval/$RUN20/summary.json"
  if [ "$FORCE" = "1" ]; then
    notify "🟧 FORCE=1: purge exp20 run_dir seed=$SEED"
    purge_dir "$OUTROOT_BASE/exp20_retrieval_eval/$RUN20"
  fi

  if [ ! -f "$SUMMARY_PATH" ]; then
    notify "▶️ exp20_retrieval_eval $RUN20"
    python scripts/run.py \
      --exp exp20_retrieval_eval \
      --config experiments/exp20_retrieval_eval/config.yaml \
      --override run_name="$RUN20" \
      "${COMMON_OVR[@]}" \
      --override split="$SPLIT"
  fi

  test -f "$SUMMARY_PATH" || (echo "[ERROR] exp20 did not produce summary.json: $SUMMARY_PATH" >&2 && exit 2)
  EVAL_ID="$(resolve_eval_id_from_summary "$SUMMARY_PATH")"
  log "[seed $SEED] exp20 eval_id=$EVAL_ID"

  CANON_METRICS="$ARTIFACTS_ROOT/eval/$EVAL_ID/metrics.json"
  test -f "$CANON_METRICS" || (echo "[ERROR] missing canonical metrics.json: $CANON_METRICS" >&2 && exit 2)

  notify "▶️ exp35_kmeans_partition_metrics $RUN35 (eval_id=$EVAL_ID)"
  python scripts/run.py \
    --exp exp35_kmeans_partition_metrics \
    --config experiments/exp35_kmeans_partition_metrics/config.yaml \
    --override run_name="$RUN35" \
    "${COMMON_OVR[@]}" \
    --override eval_id="$EVAL_ID" \
    --override split="$SPLIT" \
    --override kmeans.Ks="$(csv_to_yaml_list "$KS")" \
    --override kmeans.floor_restarts="$FLOOR_R" \
    --override heatmap.representative_K="$REP_K"

  KM_PTR="$OUTROOT_BASE/exp35_kmeans_partition_metrics/$RUN35/analysis_pointer.json"
  KM_AID="$(resolve_analysis_id_from_pointer "$KM_PTR")"
  log "[seed $SEED] exp35 analysis_id=$KM_AID"

  if [ "$PERSIST" = "1" ]; then
    notify "🟦 persist Fig3 analysis outputs (VM -> Drive) seed=$SEED"
    DRIVE_OUT_BASE="$PERSIST_ROOT/$OUTPUT_SUBPATH"
    VM_OUT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
    mkdir -p "$DRIVE_OUT_BASE"

    for pair in \
      "exp20_retrieval_eval            $RUN20" \
      "exp35_kmeans_partition_metrics  $RUN35"; do
      exp="${pair%% *}"; run="${pair#* }"
      src="$VM_OUT_BASE/$exp/$run"
      dst="$DRIVE_OUT_BASE/$exp/$run"
      if [ -d "$src" ]; then
        mkdir -p "$dst"
        rsync -ah --info=progress2 "$src/" "$dst/"
      fi
    done

    # canonical artifacts (NO features)
    if [ -d "$VM_OUT_BASE/artifacts/analysis" ]; then
      mkdir -p "$DRIVE_OUT_BASE/artifacts/analysis"
      rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/analysis/" "$DRIVE_OUT_BASE/artifacts/analysis/"
    fi
    if [ -d "$VM_OUT_BASE/artifacts/eval" ]; then
      mkdir -p "$DRIVE_OUT_BASE/artifacts/eval"
      rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/eval/" "$DRIVE_OUT_BASE/artifacts/eval/"
    fi
  fi

  if [ "$PURGE_FEATURES" = "1" ]; then
    if [ -d "$ARTIFACTS_ROOT/features" ]; then
      notify "🧹 purge artifacts/features after seed=$SEED (streaming)"
      purge_dir "$ARTIFACTS_ROOT/features"
    fi
  fi

done

notify "✅ Fig3 BUILD-ANALYSIS done (no plotting)"
disk_head
