#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export WORK_DIR=${WORK_DIR:-/home/teleop-rw8/Projects/pear-work}
export LOCAL_DIR=/tmp/pear-libero-model-demo/gpu-cache

usage() {
  printf 'Usage: %s [base|pear|CHECKPOINT_DIR]\n' "${0##*/}"
}

if (( $# > 1 )); then
  usage >&2
  exit 2
fi

case ${1-base} in
  -h|--help) usage; exit 0 ;;
  base) checkpoint="$WORK_DIR/models/Qwen3.8-27B" ;;
  pear) checkpoint="$WORK_DIR/models/Qwen3.8-27B-PEAR" ;;
  *) checkpoint="$1" ;;
esac

if [[ ! -f "$checkpoint/config.json" ]]; then
  printf 'Checkpoint config.json not found in %s\n' "$checkpoint" >&2
  exit 1
fi
checkpoint=$(cd -- "$checkpoint" && pwd -P)

source "$repo_dir/scripts/gpu_process_variables.sh" "$WORK_DIR/envs/server"
printf 'Serving checkpoint %s\n' "$checkpoint"
exec vllm serve "$checkpoint" \
  --served-model-name qwen3_8_27b --host 127.0.0.1 --port 18080 \
  --max-model-len "${PEAR_MAX_MODEL_LEN:-32768}" --max-num-seqs 1 --gpu-memory-utilization 0.90 \
  --reasoning-parser qwen3 \
  --enforce-eager
