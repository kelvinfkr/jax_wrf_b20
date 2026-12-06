"""Read the extracted Thompson release on CPU and check its table payloads."""

import argparse
import json
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="directory containing the four extracted WRF tables")
    args = parser.parse_args()
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("WRF_PY_ENABLE_JAX_COMPILATION_CACHE", "0")
    from wrf_jax.physics.module_mp_thompson import load_thompson_tables

    tables = load_thompson_tables(args.directory)
    values = {
        "qr_acr_qg": tables.qr_acr_qg.tcg_racg,
        "qr_acr_qs": tables.qr_acr_qs.tcs_racs1,
        "freezeH2O": tables.freeze_h2o.tpi_qrfz,
        "CCN_ACTIVATE": tables.tnccn_act,
    }
    for name, array in values.items():
        if not array.size or not np.isfinite(array).all():
            raise SystemExit(f"Invalid Thompson table: {name}")
    print("THOMPSON_TABLES_OK " + json.dumps({name: array.shape for name, array in values.items()}))


if __name__ == "__main__":
    main()
