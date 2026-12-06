#!/usr/bin/env bash
# Build WRF 4.5 (em_real) and WRFDA 4.5 (3D-Var) as MPI (dmpar) executables, offline.
#
# Used for the same-node timing comparison: MesoDiff on the node's GPUs against WRF + WRFDA on all
# of the node's CPU cores under MPI. Jobs on the cluster have no internet, so the sources are staged
# beforehand in $SRC (download them where internet is available):
#
#   v4.5.tar.gz                https://github.com/wrf-model/WRF/releases/download/v4.5/v4.5.tar.gz
#   netcdf-c-4.9.2.tar.gz      https://downloads.unidata.ucar.edu/netcdf-c/4.9.2/netcdf-c-4.9.2.tar.gz
#   netcdf-fortran-4.6.1.tar.gz https://downloads.unidata.ucar.edu/netcdf-fortran/4.6.1/netcdf-fortran-4.6.1.tar.gz
#   openmpi-4.1.6.tar.bz2      https://download.open-mpi.org/release/open-mpi/v4.1/openmpi-4.1.6.tar.bz2
#                              (only if the image has no mpif90/mpicc)
#
# Usage: SRC=/shared/wrf_src PREFIX=/shared/wrf45 JOBS=32 bash scripts/build_wrf_wrfda_dmpar.sh
# Result: $PREFIX/WRF/main/wrf.exe, $PREFIX/WRF/run (tables), $PREFIX/WRFDA/var/build/da_wrfvar.exe,
#         $PREFIX/build_receipt.txt (compilers, flags, SHA-256 of the executables).
#
# Compiler: GNU (gfortran/gcc), WRF's own default optimization (configure option 34, "GNU dmpar").
# NetCDF is built classic-only (no HDF5), which is all WRF/WRFDA need for these runs, and without
# its utilities (ncdump/ncgen: netcdf-c 4.9.2 ncdump does not compile with --disable-netcdf-4).
set -euo pipefail

SRC=${SRC:?set SRC to the directory with the source tarballs}
PREFIX=${PREFIX:?set PREFIX to the install directory}
JOBS=${JOBS:-16}
mkdir -p "$PREFIX/build"
LOG="$PREFIX/build/build.log"
exec > >(tee -a "$LOG") 2>&1
echo "[build] $(date -u) SRC=$SRC PREFIX=$PREFIX JOBS=$JOBS"
for t in gcc gfortran make m4 csh perl; do
  command -v "$t" >/dev/null || { echo "[build] missing tool: $t"; exit 2; }
done

# ------------------------------------------------------------------ MPI
if ! command -v mpif90 >/dev/null || ! command -v mpicc >/dev/null; then
  echo "[build] no MPI in the image: building OpenMPI"
  cd "$PREFIX/build"
  tar xf "$SRC/openmpi-4.1.6.tar.bz2"
  cd openmpi-4.1.6
  ./configure --prefix="$PREFIX/openmpi" >/dev/null
  make -j "$JOBS" >/dev/null && make install >/dev/null
  export PATH="$PREFIX/openmpi/bin:$PATH" LD_LIBRARY_PATH="$PREFIX/openmpi/lib:${LD_LIBRARY_PATH:-}"
fi
echo "[build] mpif90: $(command -v mpif90)"

# ------------------------------------------------------------------ NetCDF (classic)
export NETCDF="$PREFIX/netcdf"
if [ ! -f "$NETCDF/lib/libnetcdff.a" ] && [ ! -f "$NETCDF/lib/libnetcdff.so" ]; then
  cd "$PREFIX/build"
  tar xf "$SRC/netcdf-c-4.9.2.tar.gz"
  (cd netcdf-c-4.9.2 && CC=gcc ./configure --prefix="$NETCDF" --disable-netcdf-4 --disable-dap \
      --disable-byterange --disable-libxml2 --disable-nczarr --disable-utilities --disable-testsets >/dev/null && make -j "$JOBS" >/dev/null && make install >/dev/null)
  tar xf "$SRC/netcdf-fortran-4.6.1.tar.gz"
  (cd netcdf-fortran-4.6.1 && CC=gcc FC=gfortran CPPFLAGS="-I$NETCDF/include" LDFLAGS="-L$NETCDF/lib" \
      LD_LIBRARY_PATH="$NETCDF/lib:${LD_LIBRARY_PATH:-}" ./configure --prefix="$NETCDF" >/dev/null \
      && make -j "$JOBS" >/dev/null && make install >/dev/null)
fi
export LD_LIBRARY_PATH="$NETCDF/lib:${LD_LIBRARY_PATH:-}" NETCDF_classic=1 WRFIO_NCD_LARGE_FILE_SUPPORT=1

configure_gnu_dmpar() {  # $1 = extra configure argument ("" or "wrfda")
  # 34 = GNU (gfortran/gcc) dmpar; 1 = basic nesting (WRF only asks for it in non-DA mode).
  printf '34\n1\n' | ./configure $1 >configure.out 2>&1 || { tail -40 configure.out; exit 3; }
  # gfortran >= 10 rejects WRF's legacy argument mismatches unless told otherwise.
  if gfortran -dumpversion | awk -F. '{exit !($1 >= 10)}'; then
    grep -q -- '-fallow-argument-mismatch' configure.wrf || \
      sed -i 's/^\(FCBASEOPTS_NO_G *=.*\)$/\1 -fallow-argument-mismatch -fallow-invalid-boz/' configure.wrf
  fi
}

# ------------------------------------------------------------------ WRF em_real
if [ ! -x "$PREFIX/WRF/main/wrf.exe" ]; then
  rm -rf "$PREFIX/WRF" && mkdir -p "$PREFIX/WRF"
  tar xf "$SRC/v4.5.tar.gz" -C "$PREFIX/WRF" --strip-components=1
  cd "$PREFIX/WRF"
  configure_gnu_dmpar ""
  ./compile -j "$JOBS" em_real >compile.log 2>&1 || true
  [ -x main/wrf.exe ] || { grep -n -i " error" compile.log | head -40; exit 4; }
fi

# ------------------------------------------------------------------ WRFDA 3D-Var
if [ ! -x "$PREFIX/WRFDA/var/build/da_wrfvar.exe" ]; then
  rm -rf "$PREFIX/WRFDA" && mkdir -p "$PREFIX/WRFDA"
  tar xf "$SRC/v4.5.tar.gz" -C "$PREFIX/WRFDA" --strip-components=1
  cd "$PREFIX/WRFDA"
  configure_gnu_dmpar "wrfda"
  ./compile -j "$JOBS" all_wrfvar >compile.log 2>&1 || true
  [ -x var/build/da_wrfvar.exe ] || { grep -n -i " error" compile.log | head -40; exit 5; }
fi

# ------------------------------------------------------------------ receipt
{
  echo "built_utc: $(date -u +%FT%TZ)"
  echo "gfortran: $(gfortran --version | head -1)"
  echo "mpif90: $(mpif90 --version 2>&1 | head -1)"
  echo "mpirun: $(mpirun --version 2>&1 | head -1)"
  echo "wrf_configure: $(grep -m1 '^FCOPTIM' "$PREFIX/WRF/configure.wrf")"
  echo "wrfda_configure: $(grep -m1 '^FCOPTIM' "$PREFIX/WRFDA/configure.wrf")"
  sha256sum "$PREFIX/WRF/main/wrf.exe" "$PREFIX/WRFDA/var/build/da_wrfvar.exe"
  ls "$PREFIX/WRFDA/var/run/be.dat.cv3"
} | tee "$PREFIX/build_receipt.txt"
echo "[build] done $(date -u)"
