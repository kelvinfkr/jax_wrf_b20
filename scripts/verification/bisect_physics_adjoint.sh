#!/usr/bin/env bash
# Time the single-step adjoint with one conus scheme group at a time on top of dynamics-only.
# Usage: bisect_physics_adjoint.sh DATA_ROOT CASES_DIR OUT_DIR [TIMEOUT_S]
set -u
data=$1; cases=$2; out=$3; limit=${4:-2400}
mkdir -p "$out"
declare -A groups=(
  [mp]="mp_physics=8"
  [cu]="cu_physics=6"
  [rad]="ra_lw_physics=4,ra_sw_physics=4"
  [sfcpbl]="bl_pbl_physics=2,sf_sfclay_physics=2,sf_surface_physics=2"
  [diff]="diff_opt=2,km_opt=4"
  [sfclay]="sf_sfclay_physics=2"
  [sfclay_noah]="sf_sfclay_physics=2,sf_surface_physics=2"
  [sfclay_pbl]="sf_sfclay_physics=2,bl_pbl_physics=2"
)
for g in ${GROUPS_TO_RUN:-mp diff sfcpbl cu rad}; do
  echo "== $g (${groups[$g]})"
  timeout "$limit" python -u scripts/verification/time_derivative_step.py --physics-mode dynamics_only \
    --smooth yes --skip-tangent --override "${groups[$g]}" --data-root "$data" \
    --cases-dir "$cases/$g" --out "$out/adjoint_$g.json" 2>&1 | grep -E "^smooth=|Error|Traceback"
  echo "== $g exit ${PIPESTATUS[0]}"
done
