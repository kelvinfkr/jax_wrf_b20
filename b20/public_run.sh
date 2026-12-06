#!/usr/bin/env bash
# Public-fallback launcher: radiation-only gate matrix, 25 cases x nx16/20 x 2 seeds.
set -uo pipefail
SHARD=${1:-0}
export WRF_JAX_TABLE_DIR=/tmp/jw/b20/tables
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR=/tmp/b20-jax-cache
export WRF_PY_JAX_COMPILATION_CACHE_DIR=/tmp/b20-jax-cache
export WRF_PY_ENABLE_JAX_COMPILATION_CACHE=1
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
unset XLA_FLAGS
mkdir -p /tmp/b20-jax-cache
cd /tmp/jw
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i python -u b20/matrix_worker.py --shard "$SHARD" --nshards 8 \
    --gpu "$i" --ngpu 8 --seeds 2 --stages radiation --modes gate > "/tmp/b20-m-$i.log" 2>&1 &
done
wait
cat /tmp/b20-m-*.log
echo PUBLIC_MATRIX_DONE
