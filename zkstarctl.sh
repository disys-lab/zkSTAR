#!/usr/bin/env bash
set -euo pipefail

#zkSTAR: A zero knowledge system for time series attack detection enforcing regulatory compliance in critical infrastructure

#defaults
#hai or ornl-ps
DATASET="hai"
HYP_TEST_INT="64"
CONFIG_COMBINATION="dval_scale12/DVAL16"

UTILITY_IP="localhost"
UTILITY_PORT="6002"
UTILITY_STATS_LOGGER_PORT="6003"

#clean-local defaults (only parsed for `clean`)
CLEAN_SERVICE="all"

#utility-local defaults (only parsed for utility-setup/gen-witness/prover)
MAX_SVD_TOL="0.1"
MAX_KCR_TOL="0.1"

#regulator-local defaults (only parsed for `regulator`)
PROOF_TYPE="prediction"
TIME_INSTANCE="4"
EXAM_WITNESSES="no"
VERIFY_PROOF="yes"

#helpers
usage() {
  cat <<'EOF'
Usage:
  zkstarctl <subcommand> [global options] [subcommand options]

Subcommands:
  clean                  stop and remove zkSTAR containers (see Clean options below)
  utility-setup          compile circuits and run trusted setup (one-shot)
  utility-gen-witness    generate witnesses for the full forecast horizon (one-shot)
  utility-prover         start the prover/utility Flask server (detached)
  utility-stats-logger   start the Docker stats logger (detached)
  regulator              run the regulator client against the utility server (one-shot)

Global options:
  --dataset <hai|ornl-ps>                         (default: hai)
  --hyp-test-int <int>                            (default: 64)
  --config <combination>                          (default: dval_scale12/DVAL16)
  --utility-ip <ip>                               (default: localhost)
  --utility-port <port>                           (default: 6002)
  --utility-stats-logger-port <port>              (default: 6003)
  -h, --help

Clean options:
  --service <all|utility-setup|utility-gen-witness|utility-prover|utility-stats-logger|regulator>
                                                  (default: all)

Utility-setup options:
  --max-svd-tol <float>                           atol for SVDReconstructionCheck; baked into circuit (default: 0.1)
  --max-kcr-tol <float>                           atol for KalmanReconstructionCheck; baked into circuit (default: 0.1)

Regulator options:
  --proof-type <prediction|hypothesis>            (default: prediction)
  --time-instance <int[,int,...]>                 comma-separated DVAL interval indices (default: 4);
                                                  multiple values only allowed when --exam-hash yes
  --exam-hash <yes|no>                            (default: no)
  --verify-proof <yes|no>                         only used when --exam-hash no (default: yes)

Typical workflow:
  zkstarctl clean                                        # remove all containers
  zkstarctl clean --service regulator                    # remove only the regulator container
  zkstarctl utility-setup          --dataset hai --config dval_scale12/DVAL16
  zkstarctl utility-gen-witness    --dataset hai --config dval_scale12/DVAL16
  zkstarctl utility-prover         --dataset hai --config dval_scale12/DVAL16
  zkstarctl utility-stats-logger   --dataset hai
  # prove a single time instance and verify it:
  zkstarctl regulator --dataset hai --config dval_scale12/DVAL16 \
                      --proof-type prediction --time-instance 4 --verify-proof yes
  # inspect nonced hashes only (no proving):
  zkstarctl regulator --dataset hai --config dval_scale12/DVAL16 \
                      --proof-type prediction --time-instance 4 --exam-hash yes
EOF
}

run() {
    eval "$@"
}

extract_scale_dval() {
  s="$1"
  scale=$(echo "$s" | sed -n 's/.*[Ss][Cc][Aa][Ll][Ee]\([0-9][0-9]*\).*/\1/p')
  dval=$(echo "$s" | sed -n 's/.*[Dd][Vv][Aa][Ll]\([0-9][0-9]*\).*/\1/p')
  eval "ZKSNARK_SCALE='$scale'"
  eval "D_VAL='$dval'"
}

#parse subcommand
if [[ $# -lt 1 ]]; then usage; exit 2; fi
SUBCMD="$1"; shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    clean|utility-setup|utility-gen-witness|utility-prover|regulator)
      SUBCMD="$1"
      shift
      break
      ;;

    --dataset)
      if [[ -n "${2:-}" ]]; then
        DATASET="$2"
      else
        echo "WARNING: --dataset not provided, using default DATASET=${DATASET}"
      fi
      shift 2
      ;;

    --hyp-test-int)
      if [[ -n "${2:-}" ]]; then
        HYP_TEST_INT="$2"
      else
        echo "WARNING: --hyp-test-int not provided, using default HYP_TEST_INT=${HYP_TEST_INT}"
      fi
      shift 2
      ;;

    --config)
      if [[ -n "${2:-}" ]]; then
        CONFIG_COMBINATION="$2"
      else
        echo "WARNING: --config not provided, using default CONFIG_COMBINATION=${CONFIG_COMBINATION}"
      fi
      shift 2
      ;;

    --utility-ip)
      if [[ -n "${2:-}" ]]; then
        UTILITY_IP="$2"
      else
        echo "WARNING: --utility-ip not provided, using default UTILITY_IP=${UTILITY_IP}"
      fi
      shift 2
      ;;

    --utility-port)
      if [[ -n "${2:-}" ]]; then
        UTILITY_PORT="$2"
      else
        echo "WARNING: --utility-port not provided, using default UTILITY_PORT=${UTILITY_PORT}"
      fi
      shift 2
      ;;

    --utility-stats-logger-port)
      if [[ -n "${2:-}" ]]; then
        UTILITY_STATS_LOGGER_PORT="$2"
      else
        echo "WARNING: --utility-stats-logger-port not provided, using default UTILITY_STATS_LOGGER_PORT=${UTILITY_STATS_LOGGER_PORT}"
      fi
      shift 2
      ;;

    --service)
      if [[ -n "${2:-}" ]]; then
        CLEAN_SERVICE="$2"
      else
        echo "WARNING: --service not provided, using default CLEAN_SERVICE=${CLEAN_SERVICE}"
      fi
      shift 2
      ;;

    --max-svd-tol)
      if [[ -n "${2:-}" ]]; then
        MAX_SVD_TOL="$2"
      else
        echo "WARNING: --max-svd-tol not provided, using Python default"
      fi
      shift 2
      ;;

    --max-kcr-tol)
      if [[ -n "${2:-}" ]]; then
        MAX_KCR_TOL="$2"
      else
        echo "WARNING: --max-kcr-tol not provided, using Python default"
      fi
      shift 2
      ;;

    --proof-type)
      if [[ -n "${2:-}" ]]; then
        PROOF_TYPE="$2"
      else
        echo "WARNING: --proof-type not provided, using default PROOF_TYPE=${PROOF_TYPE}"
      fi
      shift 2
      ;;

    --exam-hash)
      if [[ -n "${2:-}" ]]; then
        EXAM_WITNESSES="$2"
      else
        echo "WARNING: --exam-hash not provided, using default EXAM_WITNESSES=${EXAM_WITNESSES}"
      fi
      shift 2
      ;;

    --verify-proof)
      if [[ -n "${2:-}" ]]; then
        VERIFY_PROOF="$2"
      else
        echo "WARNING: --verify-proof not provided, using default VERIFY_PROOF=${VERIFY_PROOF}"
      fi
      shift 2
      ;;

    --time-instance)
      if [[ -n "${2:-}" ]]; then
        TIME_INSTANCE="$2"
      else
        echo "WARNING: --time-instance not provided, using default TIME_INSTANCE=${TIME_INSTANCE}" >&2
      fi
      shift 2
      ;;

    -h|--help)
      usage
      exit 0
      ;;

    *)
      echo "WARNING: Unknown option: $1"
      usage
      exit 2
      ;;
  esac
done


#set dataset specific config
case "$DATASET" in
  hai)
    LOAD_MODEL="models/P1_all/models/five_var/20241112012039-a813795d-68ce-4d51-8de3-9f47b8e4aa74--128/a813795d-68ce-4d51-8de3-9f47b8e4aa74.pth"
    DATASET_PREFIX="P1_all"
    ALPHA="3e-2"
    CONFIG_FILE="configs_container_qs/P1_all/${CONFIG_COMBINATION}.yaml"
    ;;
  ornl-ps)
    LOAD_MODEL="models/ps_attack/models/20250410053305-608f20e7-cbda-48f9-945f-aac13049d32d--128/608f20e7-cbda-48f9-945f-aac13049d32d.pth"
    DATASET_PREFIX="ps_attack"
    ALPHA="5e-2"
    CONFIG_FILE="configs_container_qs/ps_attack/${CONFIG_COMBINATION}.yaml"
    ;;
  *)
    echo "ERROR: Invalid --dataset '$DATASET' (use hai | ornl-ps)"; exit 2 ;;
esac

#extract ZKSNARK_SCALE / D_VAL from config
extract_scale_dval "${CONFIG_COMBINATION}"
if [[ -z "${ZKSNARK_SCALE:-}" || -z "${D_VAL:-}" ]]; then
  echo "ERROR: Could not extract both ZKSNARK_SCALE and D_VAL from: '${CONFIG_COMBINATION}'" >&2
  echo "       Expected both 'scale<number>' and 'DVAL<number>' in the string." >&2
  exit 1
fi
echo "Using ZKSNARK_SCALE=${ZKSNARK_SCALE}, D_VAL=${D_VAL}"

PRELOADED_PROOF_ROOT="/utility/results/proofs/${DATASET_PREFIX}/${CONFIG_COMBINATION}/"

#sanity & env prep
#create results
mkdir -p ./results
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "ERROR: Config file not found: $CONFIG_FILE" >&2
  echo "       Check --config '${CONFIG_COMBINATION}'" >&2
  exit 1
fi
export COMPOSE_PROJECT_NAME="zk_regulator_utility_attack_detection"

#actions
case "$SUBCMD" in
  clean)
    case "${CLEAN_SERVICE}" in
      all)
        echo "Cleaning all zkSTAR containers..."
        for ctr in utility-setup utility-gen-witness utility-prover utility-stats-logger regulator; do
          docker rm -f "$ctr" 2>/dev/null && echo "Removed $ctr" || echo "Skipped $ctr (not found)"
        done
        ;;
      utility-setup|utility-gen-witness|utility-prover|utility-stats-logger|regulator)
        echo "Cleaning container: ${CLEAN_SERVICE}"
        docker rm -f "${CLEAN_SERVICE}" 2>/dev/null && echo "Removed ${CLEAN_SERVICE}" || echo "Skipped ${CLEAN_SERVICE} (not found)"
        ;;
      *)
        echo "ERROR: Unknown --service '${CLEAN_SERVICE}'"
        echo "       Valid values: all | utility-setup | utility-gen-witness | utility-prover | utility-stats-logger | regulator"
        exit 2
        ;;
    esac
    ;;

  utility-stats-logger)
    echo "Starting utility stats logger for dataset=${DATASET}"
    run "UTILITY_IP='${UTILITY_IP}' UTILITY_STATS_LOGGER_PORT='${UTILITY_STATS_LOGGER_PORT}'  \
         docker compose up -d utility-stats-logger"
    ;;

  utility-setup)
    echo "Setting up circuits for dataset=${DATASET}"
    run "LOAD_MODEL='${LOAD_MODEL}' CONFIG_FILE='${CONFIG_FILE}' ALPHA='${ALPHA}' \
         ZKSNARK_SCALE='${ZKSNARK_SCALE}' D_VAL='${D_VAL}' HYP_TEST_INT='${HYP_TEST_INT}' \
         PRELOADED_PROOF_ROOT='${PRELOADED_PROOF_ROOT}' UTILITY_IP='${UTILITY_IP}' UTILITY_PORT='${UTILITY_PORT}' \
         MAX_SVD_TOL='${MAX_SVD_TOL}' MAX_KCR_TOL='${MAX_KCR_TOL}' \
         docker compose up utility-setup"
    ;;

  utility-gen-witness)
    echo "Generating utility witnesses for dataset=${DATASET}"
    run "LOAD_MODEL='${LOAD_MODEL}' CONFIG_FILE='${CONFIG_FILE}' ALPHA='${ALPHA}' \
         ZKSNARK_SCALE='${ZKSNARK_SCALE}' D_VAL='${D_VAL}' HYP_TEST_INT='${HYP_TEST_INT}' \
         PRELOADED_PROOF_ROOT='${PRELOADED_PROOF_ROOT}' UTILITY_IP='${UTILITY_IP}' UTILITY_PORT='${UTILITY_PORT}' \
         docker compose up utility-gen-witness"
    ;;

  utility-prover)
    echo "Starting utility-prover (detached) for dataset=${DATASET} @ ${UTILITY_IP}:${UTILITY_PORT}"
    run "LOAD_MODEL='${LOAD_MODEL}' CONFIG_FILE='${CONFIG_FILE}' ALPHA='${ALPHA}' \
         ZKSNARK_SCALE='${ZKSNARK_SCALE}' D_VAL='${D_VAL}' HYP_TEST_INT='${HYP_TEST_INT}' \
         PRELOADED_PROOF_ROOT='${PRELOADED_PROOF_ROOT}' UTILITY_IP='${UTILITY_IP}' UTILITY_PORT='${UTILITY_PORT}' \
         docker compose up -d utility-prover"
    ;;

  regulator)
    echo "Running regulator client against ${UTILITY_IP}:${UTILITY_PORT}"
    run "UTILITY_IP='${UTILITY_IP}' UTILITY_PORT='${UTILITY_PORT}' UTILITY_STATS_LOGGER_PORT='${UTILITY_STATS_LOGGER_PORT}'  \
         DATASET_PREFIX='${DATASET_PREFIX}' CONFIG_COMBINATION='${CONFIG_COMBINATION}' VERIFY_PROOF='${VERIFY_PROOF}' \
         PROOF_TYPE='${PROOF_TYPE}' TIME_INSTANCE='${TIME_INSTANCE}' EXAM_WITNESSES='${EXAM_WITNESSES}' \
         docker compose run regulator"
    ;;

  *)
    echo "ERROR: Unknown subcommand '$SUBCMD'"; usage; exit 2 ;;
esac
