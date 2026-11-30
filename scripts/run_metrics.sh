#!/usr/bin/env bash
# Recompute the full metric layer from per-sample metrics.json files.
#
#   bash scripts/run_metrics.sh <eval_root> [model_label]
#
# Every script under code/metrics is pure standard-library Python and CPU only:
# it re-derives the paper metrics from the per-sample ground truth / prediction
# pairs that the validators already wrote, so no GPU and no re-inference is
# needed.  Output: <eval_root>/metrics/<task>_full.json plus summary.json.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ROOT="${1:?usage: run_metrics.sh <eval_root> [model_label]}"
MODEL="${2:-${UNISTEM_MODEL_LABEL:-$(basename "$(dirname "$CHECKPOINT")")}}"
OUT="$ROOT/metrics"
mkdir -p "$OUT"

# Paper name -> directory prefix legend (G1/U4 share the G1+U4 pass).
echo "task names (paper <- release dir):"
python3 -c "import sys; sys.path.insert(0, '$CODE_EVAL')
from release_paths import task_table; print(task_table())" 2>/dev/null || true

MAN_G1_U4="$UNISTEM_MANIFEST_G1_U4"
MAN_U1="$UNISTEM_MANIFEST_U1"
MAN_U3="$UNISTEM_MANIFEST_U3"
IMG_B1=$UNISTEM_DATA_ROOT/u1_vacancy/images
IMG_B5=$UNISTEM_DATA_ROOT/u3_dislocation/images

shopt -s nullglob
rc=0
step() {  # step <name> <cmd...>
  local name="$1"; shift
  echo "[$(date -Is)] $name"
  if "$@"; then echo "  ok   $name"; else echo "  FAIL $name"; rc=1; fi
}

# --- G1+U4: DPC field reconstruction and scalar parameters ------------------- #
if compgen -G "$ROOT/g1_u4_s*" >/dev/null; then
  step g1_u4      python3 "$CODE_METRICS/g1_u4_full_metrics.py" --root "$ROOT" --manifest "$MAN_G1_U4" \
    --model "$MODEL" --shard-pattern 'g1_u4_s\d+' --out "$OUT/g1_u4_full.json"
fi

# --- G2: denoising generation --------------------------------------------- #
if compgen -G "$ROOT/g2_s*" >/dev/null; then
  step g2 python3 "$CODE_METRICS/g2_full_metrics.py" --root "$ROOT" \
    --model "$MODEL" --out "$OUT/g2_full.json"
fi

# --- U1: vacancy point detection ------------------------------------------ #
if [[ -d "$ROOT/u1" ]]; then
  step u1 python3 "$CODE_METRICS/u1_full_metrics.py" --root "$ROOT/u1" --manifest "$MAN_U1" \
    --images_dir "$IMG_B1" --model "$MODEL" --out "$OUT/u1_full.json"
  step b1_adaptive python3 "$CODE_METRICS/u1_adaptive_metrics.py" --root "$ROOT/u1" \
    --manifest "$MAN_U1" --images_dir "$IMG_B1" --model "$MODEL" --out "$OUT/u1_adaptive.json" || true
fi

# --- U2: structure and chemistry ---------------------------------------- #
B24_DIRS=()
for d in "$ROOT"/u2_s*; do [[ -d "$d" ]] && B24_DIRS+=("$d"); done
if [[ ${#B24_DIRS[@]} -gt 0 ]]; then
  step u2_structure python3 "$CODE_METRICS/u2_full_metrics.py" --root "${B24_DIRS[@]}" \
    --model "$MODEL" --out "$OUT/u2_full.json"
fi

# --- U3: dislocation box detection ---------------------------------------- #
if [[ -d "$ROOT/u3" ]]; then
  step u3 python3 "$CODE_METRICS/u3_full_metrics.py" --root "$ROOT/u3" --manifest "$MAN_U3" \
    --images_dir "$IMG_B5" --model "$MODEL" --out "$OUT/u3_full.json"
fi

# --- aggregate -------------------------------------------------------------- #
step summary python3 - "$OUT" "$MODEL" <<'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1]); model = sys.argv[2]

# Paper task names (see README "Task naming"): G1/U4 = G1+U4, G2 = G2,
# U1 = U1, U2 = U2, U3 = U3.
try:
    from release_paths import paper_task
except Exception:  # noqa: BLE001  - metric layer must work standalone
    def paper_task(name):
        return name

agg = {"model": model, "tasks": {}}
for p in sorted(out.glob("*_full.json")):
    key = p.stem.replace("_full", "")
    try:
        agg["tasks"][key] = json.loads(p.read_text(encoding="utf-8"))
    except Exception as ex:  # noqa: BLE001
        agg["tasks"][key] = {"error": str(ex)}
    if isinstance(agg["tasks"][key], dict):
        agg["tasks"][key].setdefault("paper_task", paper_task(key))
(out / "summary.json").write_text(json.dumps(agg, indent=1), encoding="utf-8")
print(f"  wrote {out/'summary.json'}  tasks={sorted(agg['tasks'])}")
PY

echo "==============================================================="
echo "metrics rc=$rc   ->  $OUT"
exit $rc