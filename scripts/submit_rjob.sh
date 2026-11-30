#!/usr/bin/env bash
# Submit the evaluation as a batch job (rjob) and wait for it, optionally.
#
#   BAGEL_ROOT=./model/BAGEL \
#   MODEL_PATH=./model/BAGEL-7B-MoT \
#   CHECKPOINT=./model/checkpoints/0000000 \
#   bash scripts/submit_rjob.sh <stage>
#
# <stage> is one of:
#   probe   one cheap GPU, no weights loaded: interpreter, libraries, every
#           module import, BAGEL import and released manifests  (run this first)
#   smoke   small slice, proves the pipeline end to end   (UNISTEM_MAX_SAMPLES=8)
#   full    every released sample
#   metrics only recompute the metric layer from an existing eval root
#           (set UNISTEM_EVAL_ROOT to reuse one)
#
# Everything scheduler-specific is passed through the environment, so the script
# carries no cluster name, project path or image tag:
#   UNISTEM_RJOB_MOUNT        e.g. "<scheme>://<filesystem>/<project>:<mountpoint>"
#                             (comma-separated for several mounts, optional)
#   UNISTEM_RJOB_IMAGE        container image to run
#   UNISTEM_RJOB_GROUP        quota / charged group to bill the job to
#   UNISTEM_RJOB_PRIORITY     scheduler priority (default 9)
#   UNISTEM_RJOB_ARGS         extra raw flags appended to the submit command
#   UNISTEM_CONTAINER_ROOT    path of the release *inside* the container when it
#                             differs from the host path (default: identical)
#
# The release itself uses only relative paths (./model, ./data, ./runs), so run
# this from the release root or set UNISTEM_ROOT to it.
set -uo pipefail

STAGE="${1:-smoke}"
RELEASE_ROOT="${UNISTEM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
JOB_NAME="${UNISTEM_JOB_NAME:-unistem-eval-${STAGE}}"

: "${BAGEL_ROOT:?BAGEL_ROOT is not set}"
: "${MODEL_PATH:?MODEL_PATH is not set}"
: "${CHECKPOINT:?CHECKPOINT is not set}"

case "$STAGE" in
  probe)   MAX_SAMPLES=0;                           STAGES=probe ;;
  smoke)   MAX_SAMPLES="${UNISTEM_MAX_SAMPLES:-8}";  STAGES=eval ;;
  full)    MAX_SAMPLES="${UNISTEM_MAX_SAMPLES:-0}";  STAGES=eval ;;
  metrics) MAX_SAMPLES=0;                           STAGES=metrics ;;
  *) echo "unknown stage '$STAGE' (expected probe|smoke|full|metrics)" >&2; exit 2 ;;
esac

# The release is mounted at the same absolute path in the container by default;
# set UNISTEM_CONTAINER_ROOT when the scheduler maps it somewhere else.
in_container() {
  local p="$1" croot="${UNISTEM_CONTAINER_ROOT:-}"
  if [[ -n "$croot" && "$p" == "$RELEASE_ROOT"* ]]; then
    echo "${croot}${p#"$RELEASE_ROOT"}"
  else
    echo "$p"
  fi
}
REL_C="$(in_container "$RELEASE_ROOT")"

export UNISTEM_MAX_SAMPLES="$MAX_SAMPLES"
ENVSTR="UNISTEM_ROOT=$REL_C BAGEL_ROOT=$BAGEL_ROOT MODEL_PATH=$MODEL_PATH CHECKPOINT=$CHECKPOINT"
ENVSTR="$ENVSTR UNISTEM_OUT=${UNISTEM_OUT:-$REL_C/runs} UNISTEM_MAX_SAMPLES=$MAX_SAMPLES"
ENVSTR="$ENVSTR UNISTEM_STAGGER=${UNISTEM_STAGGER:-15}"
[[ -n "${UNISTEM_DEPS:-}" ]] && ENVSTR="$ENVSTR UNISTEM_DEPS=$UNISTEM_DEPS"
[[ -n "${UNISTEM_MODEL_LABEL:-}" ]] && ENVSTR="$ENVSTR UNISTEM_MODEL_LABEL=$UNISTEM_MODEL_LABEL"
[[ -n "${UNISTEM_EVAL_ROOT:-}" ]] && ENVSTR="$ENVSTR UNISTEM_EVAL_ROOT=$(in_container "$UNISTEM_EVAL_ROOT")"

case "$STAGES" in
  probe) CMD="bash $REL_C/scripts/probe_runtime.sh" ;;
  metrics)
    CMD="bash $REL_C/scripts/run_metrics.sh \${UNISTEM_EVAL_ROOT:-\$UNISTEM_OUT/full_eval_latest}" ;;
  *)
    CMD="bash $REL_C/scripts/run_full_eval_8gpu.sh && bash $REL_C/scripts/run_metrics.sh \"\${UNISTEM_EVAL_ROOT:-\$UNISTEM_OUT/full_eval_latest}\"" ;;
esac

if [[ "$STAGES" == probe ]]; then
  GPUS=1; MEM=32000; CPUS=8
elif [[ "$STAGES" == metrics ]]; then
  # The metric layer is pure CPU work over metrics.json files already on disk.
  GPUS=1; MEM="${UNISTEM_MEM:-64000}"; CPUS="${UNISTEM_CPUS:-16}"
else
  # Each of the eight workers builds a full fp32 copy of the checkpoint on the
  # host before moving it to the device, so the host needs several times the
  # checkpoint size; 900 GB host RAM (about 110 GB per device) is the measured
  # comfortable headroom for a 7B base model plus a 14.6B MoT checkpoint.
  GPUS=8; MEM="${UNISTEM_MEM:-900000}"; CPUS="${UNISTEM_CPUS:-128}"
fi

# Optional scheduler flags, only emitted when the matching variable is set.
SCHED_ARGS=()
[[ -n "${UNISTEM_RJOB_GROUP:-}" ]] && SCHED_ARGS+=("--charged-group=$UNISTEM_RJOB_GROUP")
[[ -n "${UNISTEM_RJOB_IMAGE:-}" ]] && SCHED_ARGS+=("--image=$UNISTEM_RJOB_IMAGE")
if [[ -n "${UNISTEM_RJOB_MOUNT:-}" ]]; then
  # Comma-separated, because a single mount spec itself contains a colon
  # ("<scheme>://<fs>/<project>:<mountpoint>").
  IFS=',' read -r -a _mounts <<< "$UNISTEM_RJOB_MOUNT"
  for m in "${_mounts[@]}"; do
    m="${m#"${m%%[![:space:]]*}"}"; m="${m%"${m##*[![:space:]]}"}"
    [[ -n "$m" ]] && SCHED_ARGS+=("--mount=$m")
  done
fi
[[ -n "${UNISTEM_RJOB_ARGS:-}" ]] && read -r -a _extra <<< "$UNISTEM_RJOB_ARGS" && SCHED_ARGS+=("${_extra[@]}")

echo "stage     : $STAGE   (max_samples=$MAX_SAMPLES)"
echo "release   : $REL_C"
echo "checkpoint: $CHECKPOINT"
echo "out       : ${UNISTEM_OUT:-$REL_C/runs}"
echo "gpus/cpus : $GPUS / $CPUS   memory=${MEM} MB"

# The most expensive mistake this script can make is launching eight GPUs against
# a checkpoint path that does not exist; the failure only shows up minutes later
# inside every worker.  Check it here, before the job is created.
if [[ ! -e "$CHECKPOINT" && ! -e "$CHECKPOINT/model.safetensors" && ! -e "$CHECKPOINT/ema.safetensors" && ! -e "$CHECKPOINT/model.safetensors.index.json" ]]; then
  echo "ERROR: checkpoint does not exist (or is not visible from this host): $CHECKPOINT" >&2
  echo "       pass a directory containing model.safetensors/ema.safetensors, or the file itself." >&2
  exit 3
fi

# Some clusters expose the scheduler credentials only in the login profile, which
# non-interactive shells do not source.
for f in /etc/profile.d/ssh-init.sh "$HOME/.rjob_env"; do
  if [[ -f "$f" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "$f" >/dev/null 2>&1 || true
    set -u
  fi
done

rjob submit \
  --priority="${UNISTEM_RJOB_PRIORITY:-9}" \
  --name="$JOB_NAME" \
  --gpu="$GPUS" \
  --memory="$MEM" \
  --cpu="$CPUS" \
  --private-machine=group \
  ${SCHED_ARGS[@]+"${SCHED_ARGS[@]}"} \
  -- bash -exc "export $ENVSTR; $CMD"