#!/usr/bin/env bash
# End-to-end coupled evaluation:  noisy EM image -> G2 denoise -> G1+U4 / B.* task
#
#   bash scripts/run_chain_e2e.sh            # build + evaluate
#   bash scripts/run_chain_e2e.sh --build    # stop after building the manifests
#
# For every task three conditions are compared:
#   clean  oracle upper bound  (ground-truth high-SNR image, no denoiser)
#   noisy  lower bound         (degraded image fed straight to the task model)
#   den    the deployed chain  (the G2 restoration feeds the task model)
#
# GPU usage: the G2 restoration pass is sharded across every GPU in
# UNISTEM_CHAIN_GPUS (default "0 1 2 3 4 5 6 7"); the downstream task passes
# then run one at a time on the first GPU of that list.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

CHAIN_ROOT="${UNISTEM_CHAIN_ROOT:-$UNISTEM_OUT/chain_e2e_$(date +%Y%m%d_%H%M%S)}"
G1_U4_SNRS="${G1_U4_SNRS:-2 10}"
VLM_SNRS="${VLM_SNRS:-5 10}"
read -r -a GPUS <<< "${UNISTEM_CHAIN_GPUS:-0 1 2 3 4 5 6 7}"
NGPU=${#GPUS[@]}
MAXARG=()
[[ "${UNISTEM_MAX_SAMPLES:-0}" != "0" ]] && MAXARG=(--max-samples "$UNISTEM_MAX_SAMPLES")

mkdir -p "$CHAIN_ROOT/manifests"
echo "chain root : $CHAIN_ROOT"
echo "gpus       : ${GPUS[*]}  (g2 sharded over all, tasks on gpu ${GPUS[0]})"
echo "g1_u4 snrs    : $G1_U4_SNRS"
echo "vlm snrs   : $VLM_SNRS"

BUILD=(python3 "$CODE_CHAIN/chain_e2e_build.py")
COMMON=(--data-root "$UNISTEM_DATA_ROOT" --out "$CHAIN_ROOT")

# chain_e2e_build.py takes --data-root/--out as *global* options; argparse
# requires them before the subcommand name.
build() {  # build <subcommand> [subcommand args...]
  "${BUILD[@]}" "${COMMON[@]}" "$@" \
    || { echo "  [fatal] chain_e2e_build.py $1 failed" >&2; exit 1; }
}

denoise() {  # denoise <manifest> <out_dir> <tag>
  local man="$1" od="$2" tag="$3"
  [[ -f "$man" ]] || { echo "  [skip] no manifest $man"; return 0; }
  mkdir -p "$od/shards"
  python3 "$CODE_EVAL/shard_manifest.py" "$man" "$NGPU" "$od/shards"
  local pids=()
  for i in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python3 "$CODE_EVAL/g2_validate_standalone.py" \
      --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
      --manifest "$od/shards/shard_$i.json" --output_dir "$od/s$i" \
      --step 5000 --profile sft --num_shots 0 \
      >"$CHAIN_ROOT/${tag}_g2_s$i.log" 2>&1 &
    pids+=($!)
  done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  echo "[$(date -Is)] denoise $tag rc=$rc" | tee -a "$CHAIN_ROOT/launch.log"
  return "$rc"
}

eval_a1() {  # eval_a1 <manifest> <out_dir> <tag>
  local man="$1" od="$2" tag="$3"
  [[ -f "$man" ]] || return 0
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" python3 "$CODE_EVAL/g1_u4_validate_standalone.py" \
    --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
    --manifest "$man" --output_dir "$od" \
    --sigma_log_space \
    >"$CHAIN_ROOT/${tag}_eval.log" 2>&1
  echo "[$(date -Is)] eval $tag rc=$?" | tee -a "$CHAIN_ROOT/launch.log"
}

eval_vlm() {  # eval_vlm <task> <manifest> <out_dir> <tag>
  local task="$1" man="$2" od="$3" tag="$4"
  [[ -f "$man" ]] || return 0
  local cfg extra=()
  case "$task" in
    u1)   cfg="$UNISTEM_CONFIG_DIR/sem_u1_vacancy.yaml";       extra=(--threshold 5.0) ;;
    u2_structure) cfg="$UNISTEM_CONFIG_DIR/sem_u2_structure.yaml" ;;
    *)    echo "unknown task $task" >&2; return 1 ;;
  esac
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" python3 "$CODE_EVAL/${task}_validate_standalone.py" \
    --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
    --manifest "$man" --output_dir "$od" \
    --images_dir "$CHAIN_ROOT/images" --dataset_config "$cfg" \
    ${extra[@]+"${extra[@]}"} \
    >"$CHAIN_ROOT/${tag}_eval.log" 2>&1
  echo "[$(date -Is)] eval $tag rc=$?" | tee -a "$CHAIN_ROOT/launch.log"
}

# ---------- 1. build the chain manifests ----------------------------------- #
build g1_u4-prepare --snrs "$(echo $G1_U4_SNRS | tr ' ' ',')" \
  ${MAXARG[@]+"${MAXARG[@]}"}
for task in u1 u2_structure; do
  case "$task" in
    u1)   imgs="$UNISTEM_DATA_ROOT/u1_vacancy/images" ;;
    u2_structure) imgs="$UNISTEM_DATA_ROOT/u2_structure/images" ;;
  esac
  build vlm-prepare --task "$task" \
    --images-dir "$imgs" \
    --snrs "$(echo $VLM_SNRS | tr ' ' ',')" ${MAXARG[@]+"${MAXARG[@]}"}
done

[[ "${1:-}" == "--build" ]] && { echo "manifests built under $CHAIN_ROOT/manifests"; exit 0; }

# ---------- 2. G1+U4 chain: clean / noisy / den ------------------------------ #
for s in $G1_U4_SNRS; do
  eval_a1 "$CHAIN_ROOT/manifests/g1_u4_snr${s}_clean.json" "$CHAIN_ROOT/a1_clean_snr$s" "a1_clean_snr$s"
  eval_a1 "$CHAIN_ROOT/manifests/g1_u4_snr${s}_noisy.json" "$CHAIN_ROOT/a1_noisy_snr$s" "a1_noisy_snr$s"

  denoise "$CHAIN_ROOT/manifests/g2_snr${s}.json" "$CHAIN_ROOT/a2_eval_snr$s" "g1_u4_snr$s"
  build g1_u4-denoised --snr "$s" \
    --g2-out "$CHAIN_ROOT/a2_eval_snr$s" \
    --manifest "$CHAIN_ROOT/manifests/g1_u4_snr${s}_clean.json" \
    --out-manifest "$CHAIN_ROOT/manifests/g1_u4_snr${s}_den.json"
  eval_a1 "$CHAIN_ROOT/manifests/g1_u4_snr${s}_den.json" "$CHAIN_ROOT/a1_den_snr$s" "a1_den_snr$s"
done

# ---------- 3. U1 / U2 chain: clean / noisy / den ---------------------- #
for task in u1 u2_structure; do
  for s in $VLM_SNRS; do
    eval_vlm "$task" "$CHAIN_ROOT/manifests/${task}_snr${s}_clean.json" \
      "$CHAIN_ROOT/${task}_clean_snr$s" "${task}_clean_snr$s"
    eval_vlm "$task" "$CHAIN_ROOT/manifests/${task}_snr${s}_noisy.json" \
      "$CHAIN_ROOT/${task}_noisy_snr$s" "${task}_noisy_snr$s"

    denoise "$CHAIN_ROOT/manifests/${task}_g2_snr${s}.json" \
      "$CHAIN_ROOT/${task}_a2_eval_snr$s" "${task}_snr$s"
    build vlm-denoised --task "$task" --snr "$s" \
      --g2-out "$CHAIN_ROOT/${task}_a2_eval_snr$s" \
      --manifest "$CHAIN_ROOT/manifests/${task}_snr${s}_clean.json" \
      --out-manifest "$CHAIN_ROOT/manifests/${task}_snr${s}_den.json"
    eval_vlm "$task" "$CHAIN_ROOT/manifests/${task}_snr${s}_den.json" \
      "$CHAIN_ROOT/${task}_den_snr$s" "${task}_den_snr$s"
  done
done

# ---------- 4. summarise --------------------------------------------------- #
"${BUILD[@]}" "${COMMON[@]}" summary --markdown "$CHAIN_ROOT/chain_summary.md" || true
echo "==============================================================="
echo "chain eval finished -> $CHAIN_ROOT"
[[ -f "$CHAIN_ROOT/chain_summary.md" ]] && echo "summary: $CHAIN_ROOT/chain_summary.md"
echo "==============================================================="