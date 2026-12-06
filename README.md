# jax_wrf_b20 — Brief 20 MesoDiff 25-case GPU matrix (code only)

Public, code-only mirror of the files needed to run the Brief 20 radiation gate
matrix on a GPU node without the project shared filesystem:

    git clone --depth 1 https://github.com/kelvinfkr/jax_wrf_b20 /tmp/jw
    pip install -q "jax[cuda12]" xarray netCDF4 pyyaml optax scipy
    bash /tmp/jw/b20/public_run.sh 0

The 25 ERA5 init crops are fetched at runtime from the mounted
`era5-1979-2024:v1` + `gdex-d633000:v1` datasets. `b20/tables/` holds the small
WRF land-surface/ozone tables; RRTMG data ship inside `src/`. Thompson tables
are not needed for radiation-only tasks and are not included.
