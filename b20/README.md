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

    git clone --depth 1 --filter=blob:none --sparse \
        -b codex/mesodiff-b20-fill https://github.com/kelvinfkr/jax_wrf /tmp/jw
    cd /tmp/jw && git sparse-checkout set src scripts experiments config b20
    pip install -q "jax[cuda12]" xarray netCDF4 pyyaml optax scipy
    python b20/matrix_worker.py --shard "$SHARD" --nshards 8 --gpu "$i" --ngpu 8 --seeds 2

The raw RRTMG tables are in `src/wrf_jax/physics/data/`, so no external
`WRF_JAX_TABLE_DIR` is needed.
