#!/usr/bin/env bash
# Brief 20 task wrapper: one (case, stage, nx, mode, seed) cell on one GPU.
set -uo pipefail
R=/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/fengkairui-25026/kairuifeng
case_id=$1
stage=$2
nx=$3
mode=$4
seed=${5:-0}
id="${case_id}-${stage}-nx${nx}-${mode}-s${seed}"
run="$R/b20/runs/$id"
mkdir -p "$run"
if [[ -s "$run/DONE" ]]; then
    cat "$run/DONE"
    exit 0
fi
export B20_ROOT="$R"
export B20_CODE="$R/stage-isolation-v201/source-radb7-93533e8"
export B20_DATA="$R/b20/cases"
export B20_SEED="$seed"
export B20_CHECK_LIB="$R/b20/b20-check-lib.py"
export PYTHONPATH="$R/stage-isolation-v201/source-radb7-93533e8/src:$R/envs/jax_wrf_cu12/lib/python3.12/site-packages"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR="$R/b20/jax-cache"
export WRF_PY_JAX_COMPILATION_CACHE_DIR="$R/b20/jax-cache"
export WRF_PY_ENABLE_JAX_COMPILATION_CACHE=1
export WRF_PY_JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export WRF_JAX_TABLE_DIR="$R/code/jax_wrf_timing_v55/tables"
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
unset XLA_FLAGS
mkdir -p "$R/b20/jax-cache"
start=$(date -u +%FT%TZ)
"$R/envs/uv_python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12" -u "$R/b20/b20-case-check.py" \
    --case-id "$case_id" --stage "$stage" --nx "$nx" --mode "$mode" \
    --steps 20 --out "$run/result.json" > "$run/log.txt" 2>&1
rc=$?
printf 'task=%s\ncase=%s\nstage=%s\nnx=%s\nmode=%s\nseed=%s\nstart=%s\nfinished_at=%s\nexit_code=%s\ngpu=%s\nhost=%s\n' \
    "$id" "$case_id" "$stage" "$nx" "$mode" "$seed" "$start" "$(date -u +%FT%TZ)" "$rc" \
    "${CUDA_VISIBLE_DEVICES:-?}" "$(hostname)" > "$run/DONE"
exit 0
