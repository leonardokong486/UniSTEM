#!/usr/bin/env bash
# Shared environment for every UniSTEM release script.  Source this file.
#
#   source scripts/env.sh
#
# Required environment (no defaults ship with the release):
#   BAGEL_ROOT   BAGEL code checkout that contains modeling/ and data/configs/
#   MODEL_PATH   BAGEL-7B-MoT base weights (llm_config.json, vit_config.json, ae.safetensors)
#   CHECKPOINT   fine-tuned UniSTEM checkpoint dir (containing model.safetensors)
# Optional:
#   UNISTEM_DATA_ROOT   sampled benchmark root   (default: <release>/data)
#   UNISTEM_OUT         evaluation output root   (default: <release>/runs)
#   UNISTEM_DEPS        dir holding transformers449/ and skimage0252/ (see README)
#   UNISTEM_CONFIG_DIR  dataset yaml dir         (default: <release>/code/configs)

set -uo pipefail

UNISTEM_ROOT="${UNISTEM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export UNISTEM_ROOT

export UNISTEM_DATA_ROOT="${UNISTEM_DATA_ROOT:-$UNISTEM_ROOT/data}"
export UNISTEM_CONFIG_DIR="${UNISTEM_CONFIG_DIR:-$UNISTEM_ROOT/code/configs}"
export UNISTEM_OUT="${UNISTEM_OUT:-$UNISTEM_ROOT/runs}"

# Manifest slots: the five manifests every stage runs on, resolved once here so
# the eval driver, the metric layer and the probe cannot drift apart.  The
# defaults match the bundled sample.  When UNISTEM_DATA_ROOT points at the
# full benchmark published on Hugging Face, the U1 / U2 slots must be
# overridden with its full val_manifest.json (the quick filenames there hold
# genuinely small chain-building subsets) - see the README section on the full
# benchmark.
export UNISTEM_MANIFEST_G1_U4="${UNISTEM_MANIFEST_G1_U4:-$UNISTEM_DATA_ROOT/g1_u4_field/val_manifest_local.json}"
export UNISTEM_MANIFEST_G2="${UNISTEM_MANIFEST_G2:-$UNISTEM_DATA_ROOT/g2_denoise/splits/val_manifest_local.json}"
export UNISTEM_MANIFEST_U1="${UNISTEM_MANIFEST_U1:-$UNISTEM_DATA_ROOT/u1_vacancy/val_manifest_quick.json}"
export UNISTEM_MANIFEST_U2="${UNISTEM_MANIFEST_U2:-$UNISTEM_DATA_ROOT/u2_structure/splits/val_manifest_quick.json}"
export UNISTEM_MANIFEST_U3="${UNISTEM_MANIFEST_U3:-$UNISTEM_DATA_ROOT/u3_dislocation/val_manifest.json}"
export CODE_EVAL="$UNISTEM_ROOT/code/eval"
export CODE_METRICS="$UNISTEM_ROOT/code/metrics"
export CODE_CHAIN="$UNISTEM_ROOT/code/chain"
export CODE_TOOLS="$UNISTEM_ROOT/code/tools"

: "${BAGEL_ROOT:?BAGEL_ROOT is not set - point it at the BAGEL code checkout}"
: "${MODEL_PATH:?MODEL_PATH is not set - point it at the BAGEL-7B-MoT weights}"
: "${CHECKPOINT:?CHECKPOINT is not set - point it at the fine-tuned UniSTEM checkpoint}"

# Label recorded in the aggregated metrics ("model": ...).  Defaults to the name
# of the directory that holds the checkpoint.
export UNISTEM_MODEL_LABEL="${UNISTEM_MODEL_LABEL:-$(basename "$(dirname "$CHECKPOINT")")}"

export BAGEL_ROOT MODEL_PATH CHECKPOINT
export SEM_MLLM_SCRIPTS="$CODE_EVAL"

# The pinned dependency overlay must precede the image's own site-packages:
# BAGEL depends on transformers 4.x APIs that 5.x removed (config.pad_token_id).
DEPS_PREFIX=""
if [[ -n "${UNISTEM_DEPS:-}" ]]; then
  for d in transformers449 skimage0252; do
    [[ -d "$UNISTEM_DEPS/$d" ]] && DEPS_PREFIX="$UNISTEM_DEPS/$d:$DEPS_PREFIX"
  done
fi
export PYTHONPATH="${DEPS_PREFIX}${BAGEL_ROOT}:${CODE_EVAL}:${CODE_METRICS}:${CODE_CHAIN}:${PYTHONPATH:-}"

mkdir -p "$UNISTEM_OUT"

if [[ "${UNISTEM_QUIET:-0}" != "1" ]]; then
  echo "UNISTEM_ROOT      = $UNISTEM_ROOT"
  echo "UNISTEM_DATA_ROOT = $UNISTEM_DATA_ROOT"
  echo "BAGEL_ROOT        = $BAGEL_ROOT"
  echo "MODEL_PATH        = $MODEL_PATH"
  echo "CHECKPOINT        = $CHECKPOINT"
  echo "UNISTEM_OUT       = $UNISTEM_OUT"
  [[ -n "${UNISTEM_DEPS:-}" ]] && echo "UNISTEM_DEPS      = $UNISTEM_DEPS"
fi