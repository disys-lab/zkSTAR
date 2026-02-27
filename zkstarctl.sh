#!/usr/bin/env bash
set -euo pipefail

#zkSTAR: A zero knowledge system for time series attack detection enforcing regulatory compliance in critical infrastructure

#defaults
#hai or ornl-ps
DATASET="hai"
HYP_TEST_INT="64"
CONFIG_COMBINATION="dval_scale12/DVAL16"

#PRELOAD_PROOFS? "yes" => enabled; any non-0 enables computed path
PRELOAD_PROOFS="yes"

UTILITY_IP="localhost"
UTILITY_PORT="5002"
UTILITY_STATS_LOGGER_PORT="5003"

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
  clean
  utility-gen-witness
  utility-prover
  regulator

Global options:
  --dataset <hai|ornl-ps>                         (default: hai)
  --hyp-test-int <int>                            (default: 64)
  --config <combination>                          (default: dval_scale12/DVAL16)
  --preload-proofs                                (default: yes)
  --utility-ip <ip>                               (default: localhost)
  --utility-port <port>                           (default: 5002)
  --utility-stats-logger-port <port>              (default: 5003)
  -h, --help

Regulator options:
  --proof-type <prediction|hypothesis>            (default: prediction)
  --time-instance <int[,int,...]>                 comma-separated DVAL interval indices (default: 4);
                                                  multiple values only allowed when --exam-hash yes
  --exam-hash <yes|no>                            (default: no)
  --verify-proof <yes|no>                         only used when --exam-hash no (default: yes)

Examples:
  zkstarctl clean
  zkstarctl utility-gen-witness --dataset hai --config dval_scale12/DVAL16
  zkstarctl utility-prover --dataset ornl-ps --config scale_DVAL16/scale12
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
    clean|utility-gen-witness|utility-prover|regulator)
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

    --preload-proofs)
      if [[ -n "${2:-}" ]]; then
        PRELOAD_PROOFS="$2"
      else
        echo "WARNING: --preload-proofs not provided, using default PRELOAD_PROOFS=${PRELOAD_PROOFS}"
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


##regulator local options
#if [[ "$SUBCMD" == "regulator" ]]; then
#  while [[ $# -gt 0 ]]; do
#    case "$1" in
#      --proof-type)
#        if [[ -n "${2:-}" ]]; then
#          PROOF_TYPE="$2"
#        else
#          echo "WARNING: --proof-type not provided, using default PROOF_TYPE=${PROOF_TYPE}"
#        fi
#        shift 2
#        ;;
#
#      --exam-hash)
#        if [[ -n "${2:-}" ]]; then
#          EXAM_WITNESSES="$2"
#        else
#          echo "WARNING: --exam-hash not provided, using default EXAM_WITNESSES=${EXAM_WITNESSES}"
#        fi
#        shift 2
#        ;;
#
#      --verify-proof)
#        if [[ -n "${2:-}" ]]; then
#          VERIFY_PROOF="$2"
#        else
#          echo "WARNING: --verify-proof not provided, using default VERIFY_PROOF=${VERIFY_PROOF}"
#        fi
#        shift 2
#        ;;
#
#      --time-instance)
#        if [[ -n "${2:-}" ]]; then
#          TIME_INSTANCE="$2"
#        else
#          echo "WARNING: --time-instance not provided, using default TIME_INSTANCE=${TIME_INSTANCE}" >&2
#        fi
#        shift 2
#        ;;
#
#      -h|--help)
#        usage
#        exit 0
#        ;;
#
#      *)
#        echo "WARNING: Unknown regulator option: $1" >&2
#        usage
#        exit 2
#        ;;
#    esac
#  done
#fi


#set dataset specific config
case "$DATASET" in
  hai)
    LOAD_MODEL="models/P1_all/models/five_var/20241112012039-a813795d-68ce-4d51-8de3-9f47b8e4aa74--128/a813795d-68ce-4d51-8de3-9f47b8e4aa74.pth"
    DATASET_PREFIX="P1_all"
    ALPHA="5e-3"
    CONFIG_FILE="configs_container_qs/P1_all/${CONFIG_COMBINATION}.yaml"
    ;;
  ornl-ps)
    LOAD_MODEL="models/ps_attack/models/20250410053305-608f20e7-cbda-48f9-945f-aac13049d32d--128/608f20e7-cbda-48f9-945f-aac13049d32d.pth"
    DATASET_PREFIX="ps_attack"
    ALPHA="2e-2"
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

#compute PRELOADED_PROOF_ROOT
case "${PRELOAD_PROOFS,,}" in   # ,, = lowercase in bash
  yes)
    if [[ -z "${DATASET_PREFIX}" ]]; then
      echo "ERROR: DATASET_PREFIX is not set" >&2
      exit 1
    fi
    if [[ -z "${CONFIG_COMBINATION}" ]]; then
      echo "ERROR: CONFIG_COMBINATION is not set" >&2
      exit 1
    fi
    PRELOADED_PROOF_ROOT="/utility/results/proofs/${DATASET_PREFIX}/${CONFIG_COMBINATION}/"
    ;;
  *)
    PRELOADED_PROOF_ROOT="none"
    ;;
esac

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
    echo "Cleaning docker environment..."
    run "docker compose down -v --remove-orphans"
    ;;

  utility-stats-logger)
    echo "Starting utility stats logger for dataset=${DATASET}"
    run "UTILITY_IP='${UTILITY_IP}' UTILITY_STATS_LOGGER_PORT='${UTILITY_STATS_LOGGER_PORT}'  \
         docker compose up -d utility-stats-logger"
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
         docker compose up regulator"
    ;;

  *)
    echo "ERROR: Unknown subcommand '$SUBCMD'"; usage; exit 2 ;;
esac
