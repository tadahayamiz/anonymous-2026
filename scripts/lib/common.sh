#!/usr/bin/env bash
# Common utilities for paper recipes.
# Keep this file self-contained and POSIX-ish where possible.

set -euo pipefail

# ----------------------
# Logging / notify
# ----------------------
notify () {
  local text="$1"
  if [ -n "${SLACK_WEBHOOK_URL:-}" ]; then
    # minimal JSON escaping (newline + double quote)
    text="${text//$'\n'/ }"
    text="${text//\"/\\\"}"
    curl -s -X POST -H 'Content-type: application/json' \
      --data "{\"text\":\"${text}\"}" \
      "$SLACK_WEBHOOK_URL" >/dev/null || true
  fi
}

log () {
  echo "[$(date +'%Y-%m-%d %H:%M:%S')] $*"
}

need_env () {
  local name
  for name in "$@"; do
    if [ -z "${!name:-}" ]; then
      echo "[ERROR] missing required env: $name" >&2
      return 2
    fi
  done
}

# ----------------------
# Disk / sanity checks
# ----------------------
disk_head () {
  df -h /content 2>/dev/null | sed -n '1,3p' || true
}

# ----------------------
# Helpers: JSON pointer readers
# ----------------------
need_file () {
  test -f "$1" || (echo "[ERROR] missing file: $1" >&2 && return 2)
}

resolve_eval_id_from_summary () {
  local summary_json="$1"
  need_file "$summary_json"
  python - <<'PY' "$summary_json"
import json, sys
p=sys.argv[1]
d=json.load(open(p,'r',encoding='utf-8'))
print(d['eval_id'])
PY
}

resolve_analysis_id_from_pointer () {
  local pointer_json="$1"
  need_file "$pointer_json"

  local aid
  aid="$(python - <<'PY' "$pointer_json"
import json, sys
p=sys.argv[1]
d=json.load(open(p,'r',encoding='utf-8'))
print(d.get('analysis_id',''))
PY
)"

  if [ -z "$aid" ]; then
    echo "[ERROR] analysis_id is empty in pointer: $pointer_json" >&2
    return 2
  fi

  # Validate analysis_id by existence (more robust than prefix/regex checks)
  if [ -z "${ARTIFACTS_ROOT:-}" ]; then
    echo "[ERROR] ARTIFACTS_ROOT is not set (needed to validate analysis_id)" >&2
    return 2
  fi

  local ana_dir="$ARTIFACTS_ROOT/analysis/$aid"
  if [ ! -d "$ana_dir" ]; then
    echo "[ERROR] invalid analysis_id in $pointer_json: $aid (missing: $ana_dir)" >&2
    return 2
  fi

  echo "$aid"
}

# ----------------------
# Rsync helpers
# ----------------------
rsync_dir () {
  local src="$1" dst="$2"
  test -d "$src" || (echo "[ERROR] missing dir: $src" >&2 && return 2)
  mkdir -p "$dst"
  rsync -ah --info=progress2 --inplace "$src/" "$dst/"
}

# ----------------------
# Cleanup helpers
# ----------------------
purge_dir () {
  local d="$1"
  rm -rf "$d" || true
}

# ----------------------
# Manifest (minimal, machine-readable)
# ----------------------
# Writes a JSON file with: git_hash, timestamp, env subset, resolved IDs, outputs.
# Usage:
#   emit_manifest <path> <eval_id> <graph_aid> <lp_aid> <out_dir>
emit_manifest () {
  local out_json="$1" eval_id="$2" graph_aid="$3" lp_aid="$4" out_dir="$5"

  local git_hash
  git_hash="$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"

  python - <<'PY' "$out_json" "$git_hash" "$eval_id" "$graph_aid" "$lp_aid" "$out_dir"
import json, os, sys, time
out_json, git_hash, eval_id, graph_aid, lp_aid, out_dir = sys.argv[1:]

def getenv(k):
  v=os.getenv(k)
  return v if v is not None else ""

payload={
  "git_hash": git_hash,
  "timestamp": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
  "env": {
    "PERSIST_ROOT": getenv("PERSIST_ROOT"),
    "VM_WORK_ROOT": getenv("VM_WORK_ROOT"),
    "OUTPUT_SUBPATH": getenv("OUTPUT_SUBPATH"),
    "PCAM_DATA_ROOT": getenv("PCAM_DATA_ROOT"),
    "PRETRAIN_PARENT_SUBPATH": getenv("PRETRAIN_PARENT_SUBPATH"),
    "PRETRAIN_RUN_TEMPLATE": getenv("PRETRAIN_RUN_TEMPLATE"),
    "SPLIT_OVERRIDE": getenv("SPLIT_OVERRIDE"),
    "K_OVERRIDE": getenv("K_OVERRIDE"),
    "FORCE": getenv("FORCE"),
    "CLEAN": getenv("CLEAN"),
  },
  "resolved": {
    "eval_id": eval_id,
    "graph_analysis_id": graph_aid,
    "lp_analysis_id": lp_aid,
  },
  "outputs": [],
}

# Generic manifest writer for other figures.
# Usage:
#   emit_manifest_kv <out_json> <out_dir> key=value [key=value ...]
# The resolved dict will include the provided key/value pairs.
emit_manifest_kv () {
  local out_json="$1"; shift
  local out_dir="$1"; shift

  local git_hash
  git_hash="$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"

  python - <<'PY' "$out_json" "$git_hash" "$out_dir" "$@"
import json, os, sys, time

out_json, git_hash, out_dir, *kvs = sys.argv[1:]

def getenv(k):
  v=os.getenv(k)
  return v if v is not None else ""

resolved = {}
for kv in kvs:
  if "=" not in kv:
    continue
  k, v = kv.split("=", 1)
  resolved[k] = v

payload={
  "git_hash": git_hash,
  "timestamp": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
  "env": {
    "PERSIST_ROOT": getenv("PERSIST_ROOT"),
    "VM_WORK_ROOT": getenv("VM_WORK_ROOT"),
    "OUTPUT_SUBPATH": getenv("OUTPUT_SUBPATH"),
    "PCAM_DATA_ROOT": getenv("PCAM_DATA_ROOT"),
    "PRETRAIN_PARENT_SUBPATH": getenv("PRETRAIN_PARENT_SUBPATH"),
    "PRETRAIN_RUN_TEMPLATE": getenv("PRETRAIN_RUN_TEMPLATE"),
    "SPLIT_OVERRIDE": getenv("SPLIT_OVERRIDE"),
    "K_OVERRIDE": getenv("K_OVERRIDE"),
    "FORCE": getenv("FORCE"),
    "CLEAN": getenv("CLEAN"),
    "SEED_OVERRIDE": getenv("SEED_OVERRIDE"),
  },
  "resolved": resolved,
  "outputs": [],
}

if out_dir and os.path.isdir(out_dir):
  for root, _, files in os.walk(out_dir):
    for fn in files:
      if fn.endswith((".png", ".pdf", ".json")):
        p=os.path.join(root, fn)
        payload["outputs"].append(os.path.relpath(p, out_dir))
payload["outputs"].sort()

os.makedirs(os.path.dirname(out_json), exist_ok=True)
with open(out_json, 'w', encoding='utf-8') as f:
  json.dump(payload, f, indent=2)
print(out_json)
PY
}
