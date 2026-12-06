# Brief 20 — MesoDiff GPU matrix

Self-contained GPU worker for the 25 MesoDiff v1 cases. One process per card;
each process fetches its case's ERA5 init crop from the mounted
`era5-1979-2024:v1` + `gdex-d633000:v1` datasets (13 archived levels
interpolated in log-p to the 37 WRF levels), then runs the Brief-7 isolated
stage gate or a short forward and prints one `RESULT {json}` line per task.

    python b20/matrix_worker.py --shard 0 --nshards 8 --gpu 0 --ngpu 8 --seeds 2

Tasks: 25 cases x {radiation, microphysics} x nx {16,20} x 2 seeds (gated
derivative checks) plus 25 cases x nx {64,128} x 20-step forward smokes.
Shards are assigned by `crc32(task_id) % nshards`, so eight 8-card jobs cover
the matrix disjointly. On a public-fallback node:

    git clone --depth 1 https://github.com/kelvinfkr/jax_wrf_b20 /tmp/jw
    cd /tmp/jw
    python3 -m pip install -e '.[ml,data]' 'jax[cuda12]' pyyaml
    bash b20/public_run.sh "${SHARD:-0}"

Prepare these dependencies in the runtime before scheduling the GPU job when
possible. The public runner checks the imports, prefetches the case cache,
then waits for the real exit code of each GPU worker. A scientific gate result
is recorded by the worker; I/O or dependency failures make the job exit
nonzero.

The four Thompson files in the `thompson-tables-v1` release can be verified on
CPU after checking the archive digest
`433061c3b4ca0168d1096be6354ae62d7786e293907a4f0728caf478c601aa71`:

    PYTHONPATH=src JAX_PLATFORMS=cpu python3 b20/check_thompson_tables.py extracted/

The raw RRTMG tables are in `src/wrf_jax/physics/data/`, so no external
`WRF_JAX_TABLE_DIR` is needed.
