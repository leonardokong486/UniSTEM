#!/usr/bin/env bash
# Full evaluation of one UniSTEM checkpoint on the released benchmark, 8 GPUs.
#
#   BAGEL_ROOT=... MODEL_PATH=... CHECKPOINT=... bash scripts/run_full_eval_8gpu.sh
#
# Two phases, each saturating all eight devices:
#   phase 1  G2 denoising  4 shards (GPU 0-3)   |  U1 vacancy  GPU 4
#            U2 structure 2 shards (GPU 5-6)  |  U3 dislocation GPU 7
#   phase 2  G1+U4 DPC field + scalar parameters, 8 shards (GPU 0-7)
#
# Set UNISTEM_MAX_SAMPLES=N to cap every task (smoke testing).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

MAX_SAMPLES="${UNISTEM_MAX_SAMPLES:-0}"
# Seconds of launch delay per GPU index. Every worker briefly holds a full fp32
# checkpoint copy on the host while it builds the model, so starting all eight at
# the same instant needs ~8x that footprint. A small stagger keeps the host peak
# near two concurrent loads at the cost of a couple of minutes of wall time.
STAGGER="${UNISTEM_STAGGER:-15}"
EVAL_ROOT="${UNISTEM_EVAL_ROOT:-$UNISTEM_OUT/full_eval_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$EVAL_ROOT"

G2_MANIFEST="$UNISTEM_MANIFEST_G2"
G1_U4_MANIFEST="$UNISTEM_MANIFEST_G1_U4"
U1_MANIFEST="$UNISTEM_MANIFEST_U1"
U2_MANIFEST="$UNISTEM_MANIFEST_U2"
U3_MANIFEST="$UNISTEM_MANIFEST_U3"

for m in "$G2_MANIFEST" "$G1_U4_MANIFEST" "$U1_MANIFEST" "$U2_MANIFEST" "$U3_MANIFEST"; do
  [[ -f "$m" ]] || { echo "missing manifest: $m" >&2; exit 1; }
done

mkdir -p "$EVAL_ROOT/logs"
echo "eval root: $EVAL_ROOT"
# Paper task names (G1/U4 = G1+U4, G2 = G2, U1 = U1, U2 = U2, U3 = U3).
echo "task names (paper <- release dir):"
python3 -c "import sys; sys.path.insert(0, '$CODE_EVAL')
from release_paths import task_table; print(task_table())" 2>/dev/null || true
python3 -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)" || true
nvidia-smi -L || true

run1() {  # run1 <gpu> <name> <cmd...>
  local gpu="$1" name="$2"; shift 2
  [[ "$STAGGER" != "0" ]] && sleep $((gpu * STAGGER))
  echo "[$(date -Is)] START $name gpu=$gpu" | tee -a "$EVAL_ROOT/launch.log"
  # Worker logs live in logs/ so that no log file can ever collide with the
  # shard directory names the metric layer discovers (g2_s*, u2_s*, ...).
  CUDA_VISIBLE_DEVICES="$gpu" "$@" >"$EVAL_ROOT/logs/$name.log" 2>&1
  local rc=$?
  echo "[$(date -Is)] END   $name rc=$rc" | tee -a "$EVAL_ROOT/launch.log"
  return "$rc"
}

MAXARG=()
[[ "$MAX_SAMPLES" != "0" ]] && MAXARG=(--max_samples "$MAX_SAMPLES")

wait_all() { local rc=0; for p in "$@"; do wait "$p" || rc=1; done; return "$rc"; }

# ======================= phase 1: G2 / U1 / U2 / U3 ==================== #
mkdir -p "$EVAL_ROOT/g2_shards" "$EVAL_ROOT/u2_shards"
python3 "$CODE_EVAL/shard_manifest.py" "$G2_MANIFEST"  4 "$EVAL_ROOT/g2_shards"
python3 "$CODE_EVAL/shard_manifest.py" "$U2_MANIFEST" 2 "$EVAL_ROOT/u2_shards"

PIDS=()
for g in 0 1 2 3; do
  run1 "$g" "g2_s$g" python3 "$CODE_EVAL/g2_validate_standalone.py" \
    --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
    --manifest "$EVAL_ROOT/g2_shards/shard_$g.json" \
    --output_dir "$EVAL_ROOT/g2_s$g" \
    --step 5000 --profile sft --num_shots 0 ${MAXARG[@]+"${MAXARG[@]}"} &
  PIDS+=($!)
done

run1 4 u1 python3 "$CODE_EVAL/u1_validate_standalone.py" \
  --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
  --manifest "$U1_MANIFEST" --output_dir "$EVAL_ROOT/u1" \
  --images_dir "$UNISTEM_DATA_ROOT/u1_vacancy/images" \
  --dataset_config "$UNISTEM_CONFIG_DIR/sem_u1_vacancy.yaml" \
  --threshold 5.0 --save_vis_max 3 ${MAXARG[@]+"${MAXARG[@]}"} &
PIDS+=($!)

for g in 0 1; do
  run1 $((5 + g)) "u2_s$g" python3 "$CODE_EVAL/u2_validate_standalone.py" \
    --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
    --manifest "$EVAL_ROOT/u2_shards/shard_$g.json" \
    --output_dir "$EVAL_ROOT/u2_s$g" \
    --images_dir "$UNISTEM_DATA_ROOT/u2_structure/images" \
    --dataset_config "$UNISTEM_CONFIG_DIR/sem_u2_structure.yaml" ${MAXARG[@]+"${MAXARG[@]}"} &
  PIDS+=($!)
done

run1 7 u3 python3 "$CODE_EVAL/u3_coord_validate_standalone.py" \
  --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
  --manifest "$U3_MANIFEST" --output_dir "$EVAL_ROOT/u3" \
  --images_dir "$UNISTEM_DATA_ROOT/u3_dislocation/images" \
  --dataset_config "$UNISTEM_CONFIG_DIR/sem_u3_dislocation.yaml" \
  --center_threshold_px 20.0 --iou_threshold 0.5 --save_vis_max 3 ${MAXARG[@]+"${MAXARG[@]}"} &
PIDS+=($!)

RC=0
wait_all "${PIDS[@]}" || RC=1
echo "[$(date -Is)] phase 1 done rc=$RC" | tee -a "$EVAL_ROOT/launch.log"

# ============================ phase 2: G1+U4, 8 shards ======================= #
mkdir -p "$EVAL_ROOT/g1_u4_shards"
python3 "$CODE_EVAL/shard_manifest.py" "$G1_U4_MANIFEST" 8 "$EVAL_ROOT/g1_u4_shards"

PIDS=()
for g in 0 1 2 3 4 5 6 7; do
  run1 "$g" "g1_u4_s$g" python3 "$CODE_EVAL/g1_u4_validate_standalone.py" \
    --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
    --manifest "$EVAL_ROOT/g1_u4_shards/shard_$g.json" \
    --output_dir "$EVAL_ROOT/g1_u4_s$g" \
    --sigma_log_space --save_vis_max 3 ${MAXARG[@]+"${MAXARG[@]}"} &
  PIDS+=($!)
done

wait_all "${PIDS[@]}" || RC=1
echo "[$(date -Is)] phase 2 done rc=$RC" | tee -a "$EVAL_ROOT/launch.log"

ln -sfn "$EVAL_ROOT" "$UNISTEM_OUT/full_eval_latest" 2>/dev/null || true
echo "==============================================================="
echo "full eval finished rc=$RC"
echo "EVAL_ROOT=$EVAL_ROOT"
echo "next: bash scripts/run_metrics.sh \"$EVAL_ROOT\""
echo "==============================================================="
exit $RC