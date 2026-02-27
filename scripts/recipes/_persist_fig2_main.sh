#!/usr/bin/env bash
# Persist Fig2 MAIN outputs (plot-only) to Drive.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ENV_FILE="$1"
RUN91="$2"

# Optional: analysis ids to persist
ANALYSIS_ID_IN="${3:-}"
ANALYSIS_IDS_STR_IN="${4:-}"
ANALYSIS_IDS_FILE_IN="${5:-}"
CALIB_ANALYSIS_ID_IN="${6:-}"

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# shellcheck disable=SC1091
source scripts/lib/common.sh

need_env PERSIST_ROOT VM_WORK_ROOT OUTPUT_SUBPATH

VM_OUT_BASE="$VM_WORK_ROOT/$OUTPUT_SUBPATH"
DRIVE_OUT_BASE="$PERSIST_ROOT/$OUTPUT_SUBPATH"

SRC="$VM_OUT_BASE/exp91_plot_fig2/$RUN91"
DST="$DRIVE_OUT_BASE/exp91_plot_fig2/$RUN91"

log "Persist Fig2 MAIN: $SRC -> $DST"
mkdir -p "$DST"
rsync -ah --info=progress2 "$SRC/" "$DST/"

collect_ids () {
  python - <<'PY' "$ANALYSIS_ID_IN" "$ANALYSIS_IDS_STR_IN" "$ANALYSIS_IDS_FILE_IN" "$CALIB_ANALYSIS_ID_IN"
import json, sys

aid=sys.argv[1].strip()
ids_str=sys.argv[2].strip()
ids_file=sys.argv[3].strip()
calib=sys.argv[4].strip()

ids=[]
if aid:
  ids.append(aid)
if ids_str:
  ids.extend([x for x in ids_str.split() if x])
if ids_file:
  try:
    with open(ids_file,'r',encoding='utf-8') as f:
      data=f.read().strip()
    # Accept either JSON list or whitespace/newline separated.
    try:
      v=json.loads(data)
      if isinstance(v,list):
        ids.extend([str(x) for x in v])
      else:
        ids.append(str(v))
    except Exception:
      ids.extend([x for x in data.split() if x])
  except FileNotFoundError:
    pass
if calib:
  ids.append(calib)

# unique preserve order
seen=set(); out=[]
for x in ids:
  if x and x not in seen:
    seen.add(x)
    out.append(x)

print("\n".join(out))
PY
}

# Persist canonical artifacts needed for plotting (analysis + optional eval)
if [ -d "$VM_OUT_BASE/artifacts/analysis" ]; then
  while IFS= read -r aid; do
    [ -n "$aid" ] || continue
    local_src="$VM_OUT_BASE/artifacts/analysis/$aid"
    if [ -d "$local_src" ]; then
      local_dst="$DRIVE_OUT_BASE/artifacts/analysis/$aid"
      log "Persist artifacts/analysis/$aid"
      mkdir -p "$local_dst"
      rsync -ah --info=progress2 "$local_src/" "$local_dst/" || true
    else
      log "[SKIP] missing artifacts/analysis/$aid"
    fi
  done < <(collect_ids)
fi

if [ -d "$VM_OUT_BASE/artifacts/eval" ]; then
  log "Persist artifacts/eval (best-effort)"
  mkdir -p "$DRIVE_OUT_BASE/artifacts/eval"
  rsync -ah --info=progress2 "$VM_OUT_BASE/artifacts/eval/" "$DRIVE_OUT_BASE/artifacts/eval/" || true
fi

log "DONE persist Fig2 MAIN"
