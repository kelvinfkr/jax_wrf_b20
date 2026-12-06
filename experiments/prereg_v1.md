# MesoDiff fair comparison — pre-registration v1

Status: **frozen before any forecast is run**.  Any change after this file is
committed is recorded in a new version and the reason is stated; the primary
endpoint below is not changed after seeing scores.

- Date frozen: 2026-12-06
- Case list: `experiments/mesodiff_cases_v1.yaml` (25 cases, all 2020)
- Code freeze for the model: the commit that passes the derivative gate
  (`codex/thompson-mask-jvp` plus the radiation fix, see `out7.md`)
- Artifact hash of this file and the case list are recorded with every run.

## 1. Question and hypotheses

The claim under test is **not** that a numerical weather model beats machine
learning everywhere.  It is that a differentiable 3 km WRF, with an exact
discrete adjoint, is better on the scales where ML global models are
structurally weak, and that the adjoint buys skill over the same model without
data assimilation.

- **H1 (convective precipitation).** At 3 km and 0–48 h, MesoDiff has higher
  FSS than GraphCast and GenCast for heavy precipitation, at equal lead time and
  on the same verification grid.
- **H2 (adjoint DA).** Adjoint 4D-Var improves FSS and hurricane track /
  intensity over the same model without DA, at fixed forecast length.
- **H3 (cost).** The H100-seconds per forecast for MesoDiff is stated and
  compared with HRRR and with ML inference (plus amortised training cost,
  reported separately).  A skill gain that costs orders of magnitude more is
  reported as such.

Anything not listed below is exploratory and is labelled so.

## 2. Arms

| arm | description | precip field |
|---|---|---|
| `noda` | MesoDiff 3 km, no data assimilation, ERA5 initial/boundary | model output |
| `adj4dvar` | same model, 6 h adjoint 4D-Var window ending at init | model output |
| `hrrr` | HRRR CONUS 3 km archive, same init cycle | HRRR APCP |
| `graphcast` | WeatherBench2 GraphCast 0.25°, 12-hourly initialisations | 6 h / 24 h accumulation |
| `pangu` | WeatherBench2 Pangu 0.25°, 12-hourly initialisations | **none in WB2** |
| `gencast` | WeatherBench2 GenCast 0.25°, 56 members, 12-hourly | 12 h / 24 h accumulation |

Pangu is scored only on track, intensity and kinetic-energy spectrum.  GenCast
is used as its 56-member mean for deterministic scores and, secondarily, as an
ensemble for probabilistic scores; the deterministic comparison uses the mean.

## 3. Case set and exclusions

The 25 cases in `mesodiff_cases_v1.yaml` are fixed.  They are stratified by
season (DJF 6, MAM 7, JJA 6, SON 6) and by region (Gulf Coast, Southeast,
Midwest, Plains, Northeast, Pacific Northwest, California).  All are inside the
2020 overlap of HRRR, GraphCast and GenCast.  No case is added after a score is
seen.

A case is excluded, and the exclusion reported, only if:

1. more than 10 % of the hourly verification grid inside the domain is missing
   for the 48 h window;
2. the ERA5 initial or boundary file is missing/corrupt;
3. the HRRR cycle is missing from the archive.

Excluded cases are not replaced.  The number of analysed cases is reported with
every aggregate.

## 4. Forecast protocol

- Grid: 3 km, 20 vertical levels, domains as in the case list, 48 h, hourly
  output, one deterministic member.
- Initial and lateral boundary conditions: ERA5 pressure levels, 6-hourly,
  linearly interpolated to the model step; same files for every arm that can
  use them.
- Physics: Thompson microphysics, MYJ PBL, RRTMG radiation, Noah land surface,
  Tiedtke cumulus (off in the 3 km inner domain).  The same physics is used for
  `noda` and `adj4dvar`.
- DA: 6 h window ending at the initial time, NEXRAD Level II reflectivity and
  radial velocity from the three nearest sites, same observation operator and
  error model for all DA runs, fixed 20 outer / 40 inner iterations.  The DA
  configuration is frozen with the code commit.
- No case-dependent tuning of physics, DA weights, or forecast length.

## 5. Verification data

| quantity | primary source | path / status |
|---|---|---|
| hourly precipitation | MRMS MultiSensor_QPE_01H Pass2 | `s3://noaa-mrms-pds/CONUS/MultiSensor_QPE_01H_Pass2_00.00/YYYYMMDD/`; starts **2020-10-14** |
| daily precipitation | NOAA Stage IV daily netCDF | `https://water.noaa.gov/resources/downloads/precip/stageIV/YYYY/MM/DD/nws_precip_1day_YYYYMMDD_conus.nc` (~3.7 MB/day) |
| hourly Stage IV | NCAR RDA ds507.5 | requires a free RDA account; the endpoint returned HTTP 503 from this network, so hourly Stage IV is **not** the primary source |
| radar for DA | NEXRAD Level II | AWS `s3://noaa-nexrad-level2/YYYY/MM/DD/` |
| HRRR | AWS `s3://noaa-hrrr-bdp-pds/hrrr.YYYYMMDD/conus/` | 3 km, f00–f48 |
| ML | WeatherBench2 on GCS | paths in the case list |

Because anonymous hourly Stage IV is not reachable here, the 25-case primary
precipitation endpoint uses **24 h accumulations** (section 6.1); hourly FSS is
a secondary endpoint on the MRMS-covered subset and is extended to all cases
if RDA access is granted.  This is a data-availability constraint, not a
post-hoc choice.

## 6. Metrics (fixed)

### 6.1 Primary endpoint — precipitation FSS over all 25 cases

Fractions Skill Score on **24 h accumulated precipitation**, thresholds
**24, 120 and 240 mm (24 h)^-1** (the same 1, 5 and 10 mm h^-1 mean rates),
neighbourhoods **20 and 40 km**, at lead times 24 h and 48 h.  The score is
computed on the common 3 km verification grid after conservative regridding of
each arm; the same mask and the same neighbourhood code are used for every arm.

- The single primary test is **mean FSS at 24 h lead, 40 km, 120 mm (24 h)^-1,
  averaged over the 25 cases, `adj4dvar` vs `graphcast`**, with the paired
  bootstrap in section 7.  All other FSS cells are secondary and reported with
  confidence intervals but without a significance claim.
- Secondary: **hourly FSS at 1, 5 and 10 mm h^-1** on the four MRMS-covered
  cases (Delta, Zeta, Eta, December nor'easter), 20/40 km.  GraphCast 6 h and
  GenCast 12 h accumulations are disaggregated uniformly in time for this
  secondary endpoint; the disaggregation is reported as an approximation.
- Pangu is absent from all precipitation scores because WeatherBench2 Pangu has
  no precipitation variable.

### 6.2 Hurricane track and intensity (7 hurricane cases)

- Track error: great-circle distance between the model MSLP minimum and the
  NHC best-track position, every 6 h from 0 to 48 h.  Report mean and 95 % CI
  by lead time.
- Intensity MAE: MSLP (hPa) and maximum 10 m wind (m s^-1) against the NHC
  best track, every 6 h.
- Radius of maximum wind is reported only if a common objective definition can
  be applied to all arms; it is exploratory.

### 6.3 Kinetic-energy spectrum (all 25 cases)

- Field: 500 hPa horizontal wind, one snapshot at 24 h and 48 h.
- 2-D power spectrum on each arm's native grid, then the slope is fitted in the
  common resolved band **200–1000 km** (wavelength); no regridding before the
  spectral transform.
- Reported quantity: least-squares slope of log power vs log wavenumber, and
  the ratio of power at 200 km to power at 1000 km.  Reference: −5/3 in the
  mesoscale band.  Exploratory for arms whose native resolution is coarser than
  the band (all ML arms are 0.25°, so the 200 km end is only ~7 grid lengths).

### 6.4 Mass and energy residuals (all 25 cases)

- Dry-air mass drift: domain integral of dry-air mass at 0, 24 and 48 h,
  normalised by the initial mass; boundary flux is accounted for with the same
  budget code for every arm.
- Total energy drift: domain integral of moist total energy (internal +
  gravitational + latent + kinetic) with the same boundary-flux correction.
- Report per 24 h; the numerical model is expected to be near machine
  precision, ML arms are diagnosed but not credited with conservation.

### 6.5 Cost (all 25 cases)

- `H100-seconds per forecast`: median steady-state wall time × number of H100
  cards over five repetitions, excluding one-time compilation and I/O.
- For ML arms: inference H100-seconds on the same hardware, plus training
  cost amortised over the number of forecasts in the study, reported separately.
- HRRR: operational cost is taken from the published production configuration
  and stated as an estimate, not measured here.

## 7. Statistics

- Paired bootstrap over cases, 10,000 resamples, percentile 95 % CI.
- The primary endpoint is a single pre-specified comparison.  All other
  comparisons are secondary/exploratory; p-values are not used to promote a
  secondary metric to a claim.
- Missing values are never imputed for the primary endpoint; a case with
  missing verification is excluded under section 3.
- If the 95 % CI of the primary difference crosses zero, the result is reported
  as "no detected difference", not as a win.

## 8. Derivative gate (blocking)

No `adj4dvar` run is allowed until, for every case × stage × nx ∈ {16, 20}
combination, the isolated stage check reports finite values and

- `dot_rel`, `dot_rel_eager` ≤ 1e-4,
- `tl_vs_eager`, `ad_vs_eager` ≤ 1e-5,

with the gate script exiting 0.  The paper's measured working-precision dot
test is 4.1 × 10^-7 (`docs/paper/mesodiff_4dvar.md:516`); the gate above is a
loose guard against a broken stage, not a substitute for that measurement.
A failed gate blocks the whole DA arm.

## 9. What would falsify the claim

- H1 is falsified if the primary FSS difference is ≤ 0 with a CI excluding 0.
- H2 is falsified if `adj4dvar` is not better than `noda` on the primary
  precipitation endpoint and on track error with a CI excluding 0.
- H3 is reported as a cost table regardless of skill; a large skill gain at
  disproportionate cost is not presented as a practical win.

## 10. Artefacts

Every run writes: config, git commit, container image, case id, init time,
random seed, wall time, card count, and the verification JSON.  The analysis
scripts are versioned with the paper; no manual editing of scores.
