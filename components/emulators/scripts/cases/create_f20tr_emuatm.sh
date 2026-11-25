#!/bin/bash
# Create an emulator case set up as the E3SMv3 historical member the emulators
# were trained on (v3.LR.historical_0101), so the land starts where the
# training stream was:
#   F20TR-EMUATM   fme/ACE atmosphere over prognostic ELM; prescribed ocean and sea ice
#   WCYCL20TR-EMU  ACE atmosphere, Samudra ocean and its sea ice, over prognostic ELM
#
# Usage: create_f20tr_emuatm.sh CASEDIR [options]
#   --mach pm-gpu|pm-cpu   (default pm-gpu; ACE runs on rank 0's GPU)
#   --start YYYY-MM-DD     (default 1995-01-01, held out; needs a member ELM restart then)
#   --days N               (default 5)
#   --project ACCOUNT      (default e3sm_g on pm-gpu, e3sm on pm-cpu)
#   --member-ocean         prescribe SST and sea ice from the member itself (see make_member_sst.py)
#   --output-root DIR      (default /pscratch/sd/m/mahf708/emu-atmlnd-data/scratch)
#   --driver mct|moab      (default mct)
#   --compset F20TR-EMUATM|WCYCL20TR-EMU   (default F20TR-EMUATM)
#   --ntasks N             MPI ranks for every component (default 128: on pm-gpu that is
#                          2 nodes; ELM's BGC needs ~4 GB per rank at 64 ranks per node)
#   --no-build
#
# Site-specific locations come from the case variables EMULATOR_MEMBER_DIR, EMULATOR_DATA_DIR and
# EMULATOR_INPUTDATA (docs/PORTING.md); environment variables of the same names override them.
# EMULATOR_PYTHON (a python with xarray) generates the member ocean file; EMULATOR_OUTPUT_ROOT sets --output-root.
set -euo pipefail

CASE=${1:?usage: create_f20tr_emuatm.sh CASEDIR [options]}; shift
MACH=pm-gpu START=1995-01-01 DAYS=5 PROJECT= MEMBER_OCEAN=0 BUILD=1 DRIVER=mct COMPSET=F20TR-EMUATM NTASKS=128
OUTROOT=${EMULATOR_OUTPUT_ROOT:-/pscratch/sd/m/mahf708/emu-atmlnd-data/scratch}
while [ $# -gt 0 ]; do
  case $1 in
    --mach) MACH=$2; shift ;;
    --start) START=$2; shift ;;
    --days) DAYS=$2; shift ;;
    --project) PROJECT=$2; shift ;;
    --member-ocean) MEMBER_OCEAN=1 ;;
    --output-root) OUTROOT=$2; shift ;;
    --driver) DRIVER=$2; shift ;;
    --compset) COMPSET=$2; shift ;;
    --ntasks) NTASKS=$2; shift ;;
    --no-build) BUILD=0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
[ -z "$PROJECT" ] && { [ "$MACH" = pm-gpu ] && PROJECT=e3sm_g || PROJECT=e3sm; }

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
EMULATOR_PYTHON=${EMULATOR_PYTHON:-/pscratch/sd/m/mahf708/ace/.venv/bin/python}

case $COMPSET in
  F20TR-EMUATM) RES=gauss180x360_r05_IcoswISC30E3r5 ;;
  WCYCL20TR-EMU) RES=gauss180x360_r05_gauss180x360
                 [ "$MEMBER_OCEAN" = 1 ] && { echo "--member-ocean is for F20TR-EMUATM" >&2; exit 2; } ;;
  *) echo "unknown compset $COMPSET" >&2; exit 2 ;;
esac
"$SRC/cime/scripts/create_newcase" --case "$CASE" --compset "$COMPSET" \
  --res "$RES" --mach "$MACH" --compiler gnu --project "$PROJECT" \
  --driver "$DRIVER" --output-root "$OUTROOT"
cd "$CASE"
for v in EMULATOR_MEMBER_DIR EMULATOR_DATA_DIR EMULATOR_INPUTDATA; do
  [ -n "${!v:-}" ] && ./xmlchange "$v=${!v}"
done
MEMBER=$(./xmlquery --value EMULATOR_MEMBER_DIR)
DATA=$(./xmlquery --value EMULATOR_DATA_DIR)
INPUTDATA=$(./xmlquery --value EMULATOR_INPUTDATA)

./xmlchange RUN_STARTDATE="$START",STOP_OPTION=ndays,STOP_N="$DAYS",DOUT_S=FALSE
./xmlchange HIST_OPTION=nhours,HIST_N=6          # coupler history: every x2a/a2x field
./xmlchange NTASKS="$NTASKS",ROOTPE=0            # all components on all ranks; emulators on rank 0's GPU
DEVICE=cpu; [ "$MACH" = pm-gpu ] && DEVICE=cuda
./xmlchange EMULATORATM_DEVICE=$DEVICE
[ "$COMPSET" = WCYCL20TR-EMU ] && ./xmlchange EMULATOROCN_DEVICE=$DEVICE

ELM_IC=$MEMBER/v3.LR.historical_0101.aigo.elm.r.${START}-00000.nc
[ -f "$ELM_IC" ] || { echo "no member ELM restart $ELM_IC" >&2; exit 1; }
cat >> user_nl_elm <<EOF
 ! As the training member (v3.LR.historical_0101):
 ! its land state at the start date,
 finidat = '$ELM_IC'
 ! the member's pairing of its land-use file with this surface dataset,
 check_dynpft_consistency = .false.
 ! Hourly land surface for the coupling checks
 hist_fincl2 = 'TSA','TG','TV','FSH','EFLX_LH_TOT','FSDS','FLDS','FSR','FIRE','RAIN','SNOW','QBOT','TBOT','PBOT','WIND','H2OSNO','SOILWATER_10CM'
 hist_nhtfrq = 0, -1
 hist_mfilt  = 1, 24
EOF

if [ "$((10#${START:0:4}))" -lt 2015 ]; then
  # E3SMv3's historical land use (natpft=17); master's default for this
  # configuration (c211019) is laid out for crops (natpft=15 + cft=2)
  cat >> user_nl_elm <<'EOF2'
 flanduse_timeseries = '${DIN_LOC_ROOT}/lnd/clm2/surfdata_map/landuse.timeseries_0.5x0.5_hist_simyr1850-2015_c240308.nc'
EOF2
else
  # after 2015 the member ran SSP2-4.5 land use, nitrogen deposition and population density
  cat >> user_nl_elm <<'EOF2'
 flanduse_timeseries = '${DIN_LOC_ROOT}/lnd/clm2/surfdata_map/landuse.timeseries_0.5x0.5_ssp2_rcp45_simyr2015-2100_c240408.nc'
 stream_fldfilename_ndep = '${DIN_LOC_ROOT}/lnd/clm2/ndepdata/fndep_elm_cbgc_exp_simyr1849-2101_1.9x2.5_ssp245_c240903.nc'
 stream_year_last_ndep = 2100
 stream_fldfilename_popdens = '${DIN_LOC_ROOT}/lnd/clm2/firedata/elmforc.Li_20181205_mod_hist_SSP2_CMIP6_hdm_0.5x0.5_AVHRR_simyr1850-2100_c240906.nc'
 stream_year_last_popdens = 2100
EOF2
fi

if [ "$MEMBER_OCEAN" = 1 ]; then
  # The member's own 5-day SST and sea ice, the year before through the year after the start
  Y=${START:0:4}; Y0=$((10#$Y - 1)); Y1=$((10#$Y + 1))
  SST=$DATA/member-ocean/sst_ice_v3.LR.historical_0101_gauss180x360_${Y0}-${Y1}.nc
  if [ ! -f "$SST" ]; then
    mkdir -p "$DATA/member-ocean"
    "$EMULATOR_PYTHON" "$SRC/components/emulators/python/tools/make_member_sst.py" "$SST" $Y0 $Y1 \
      "$MEMBER/v3.LR.historical_0101.aigo.mpaso.hist.am.fmeDerivedFields5D.{year}-*.remapped.nc" \
      "$MEMBER/v3.LR.historical_0101.aigo.mpassi.hist.am.fmeSeaiceDerivedFields5D.{year}-*.remapped.nc"
  fi
  ./xmlchange SSTICE_DATA_FILENAME="$SST",SSTICE_GRID_FILENAME="$INPUTDATA/share/domains/domain.ocn.gauss180x360_IcoswISC30E3r5.20261123.nc"
  ./xmlchange SSTICE_YEAR_ALIGN=$Y0,SSTICE_YEAR_START=$Y0,SSTICE_YEAR_END=$Y1
fi

./case.setup
[ "$BUILD" = 1 ] && ./case.build
echo "created $CASE"
