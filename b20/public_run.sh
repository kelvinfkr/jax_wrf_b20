#!/usr/bin/env bash
# Public-fallback launcher: radiation-only gate matrix, 25 cases x nx16/20 x 2 seeds.
set -euo pipefail
SHARD=${1:-0}
PY=${PYTHON:-python3}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! "$SHARD" =~ ^[0-7]$ ]]; then
  echo "Expected a matrix shard in 0–7." >&2
  exit 2
fi
export B20_CODE="$ROOT" PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export WRF_JAX_TABLE_DIR=${WRF_JAX_TABLE_DIR:-$ROOT/b20/tables}
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR=/tmp/b20-jax-cache
export WRF_PY_JAX_COMPILATION_CACHE_DIR=/tmp/b20-jax-cache
export WRF_PY_ENABLE_JAX_COMPILATION_CACHE=1
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
unset XLA_FLAGS
cd "$ROOT"
JAX_PLATFORMS=cpu "$PY" -c 'import flax, jax, netCDF4, optax, scipy, xarray, yaml'
"$PY" -u b20/matrix_worker.py --prefetch
log_dir=$(mktemp -d "${TMPDIR:-/tmp}/b20-matrix.XXXXXX")
pids=()
for i in {0..7}; do
  CUDA_VISIBLE_DEVICES=$i "$PY" -u b20/matrix_worker.py --shard "$SHARD" --nshards 8 \
    --gpu "$i" --ngpu 8 --seeds 2 --stages radiation --modes gate > "$log_dir/worker-$i.log" 2>&1 &
  pids+=("$!")
done
rc=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "PUBLIC_MATRIX_WORKER card=$i exit_code=0"
  else
    status=$?
    echo "PUBLIC_MATRIX_WORKER card=$i exit_code=$status" >&2
    rc=1
  fi
  cat "$log_dir/worker-$i.log"
done
if (( rc )); then
  exit "$rc"
fi
echo PUBLIC_MATRIX_DONE
