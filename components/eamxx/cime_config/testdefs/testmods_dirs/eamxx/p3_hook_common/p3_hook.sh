# Shared by the p3_hook_* testmods (and p3_warm_rain_emulator): turn on the named hook
# p3.warm_rain in MODE with PACKAGE, and add an output stream with state and raw hook rates
# (the p3_hook_* fields carry a "named_hook" provenance attribute). POSIX sh.
#   . p3_hook.sh; p3_hook MODE PACKAGE [autoconv_fallback_scale] [state_only]
# (state_only: the stream lists no p3_hook_* fields, so hook-off and hook-on cases share it)
# Until a python with numpy (and torch, for SDM) is part of the machine environment, it
# comes from the environment: EAMXX_INFERENCE_PYTHON.
p3_hook() {
  set -e
  if [ -z "$EAMXX_INFERENCE_PYTHON" ]; then
    echo "ERROR: p3_hook testmods need EAMXX_INFERENCE_PYTHON in the environment" >&2
    exit 1
  fi
  MODE=$1; PACKAGE=$2; SCALE=${3:-1.0}; STATE_ONLY=${4:-}
  EAMXX="$CIMEROOT/../components/eamxx"
  ATMCHANGE="$EAMXX/scripts/atmchange"
  ./xmlchange EAMXX_INFERENCE_PYTHON="$EAMXX_INFERENCE_PYTHON"   # the case owns the embedded python
  "$ATMCHANGE" p3::hooks::warm_rain::mode="$MODE" -b
  "$ATMCHANGE" p3::hooks::warm_rain::package="$PACKAGE" -b
  "$ATMCHANGE" p3::hooks::warm_rain::autoconv_fallback_scale="$SCALE" -b
  CASEROOT=$(./xmlquery --value CASEROOT)
  case "$(./xmlquery --value ATM_GRID)" in *pg2*) PG=pg2 ;; *) PG=gll ;; esac
  FIELDS="T_mid qc qr nc nr precip_liq_surf_mass"
  if [ "$MODE" != off ] && [ -z "$STATE_ONLY" ]; then
    FIELDS="$FIELDS p3_hook_qc2qr_autoconv_tend p3_hook_qc2qr_accret_tend p3_hook_use_cloud"
  fi
  YAML_FILE="$CASEROOT/eamxx_p3_hook_output.yaml"
  rm -f "$YAML_FILE"   # idempotent if the testmod is applied again
  # the prefix stays ${CASE}: buildnml expands it per case (PEM/ERS clones get their own)
  "$EAMXX/scripts/edit-output-stream" -g -f "$YAML_FILE" --avg-type INSTANT --freq HIST_N \
    --freq-units HIST_OPTION --prefix '${CASE}.scream.hook.h' --grid "physics_${PG}" --fields $FIELDS
  # append the stream once (idempotent if the testmod is applied again)
  if ! "$EAMXX/scripts/atmquery" output_yaml_files 2>/dev/null | grep -q "eamxx_p3_hook_output.yaml"; then
    "$ATMCHANGE" output_yaml_files+="$YAML_FILE" -b
  fi
  set +e
}
