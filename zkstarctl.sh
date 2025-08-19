#!/usr/bin/env bash
set -euo pipefail

#zkSTAR: A zero knowledge system for time series attack detection enforcing regulatory compliance in critical infrastructure

# -------------------------- defaults --------------------------
DATASET="hai"                                   # hai | ornl-ps
HYP_TEST_INT="64"
CONFIG_COMBINATION="dval_scale12/DVAL16"
PRELOADED_PROOF_ROOT_INPUT="0"                  # "0" => disabled; any non-0 enables computed path
UTILITY_IP="localhost"
UTILITY_PORT="5002"
DRY_RUN=0

# regulator-local defaults (only parsed for `regulator`)
PROOF_TYPE="prediction"
TIME_INSTANCE="4"

# -------------------------- helpers ---------------------------
usage() {
  cat <<'EOF'
Usage:
  zkstarctl <subcommand> [global options] [subcommand options]

Subcommands:
  clean
  utility-gen-witness
  utility-prover
  regulator [--proof-type <prediction|hypothesis>] [--time-instance <value>]

Global options:
  --dataset <hai|ornl-ps>            (default: hai)
  --hyp-test-int <int>               (default: 64)
  --config <combination>             (default: dval_scale12/DVAL16)
  --preloaded-proof-root <0|path>    (default: 0)
  --utility-ip <ip>                  (default: localhost)
  --utility-port <port>              (default: 5002)
  --dry-run                          (print commands, don't execute)
  -h, --help

Examples:
  zkstarctl clean
  zkstarctl utility-gen-witness --dataset hai --config dval_scale12/DVAL16
  zkstarctl utility-prover --dataset ornl-ps --config scale_DVAL16/scale12
  zkstarctl regulator --dataset hai --config dval_scale12/DVAL16 \
                  --proof-type prediction --time-instance 4
EOF
}

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    eval "$@"
  fi
}

extract_scale_dval() {
  s="$1"
  scale=$(echo "$s" | sed -n 's/.*[Ss][Cc][Aa][Ll][Ee]\([0-9][0-9]*\).*/\1/p')
  dval=$(echo "$s" | sed -n 's/.*[Dd][Vv][Aa][Ll]\([0-9][0-9]*\).*/\1/p')
  eval "ZKSNARK_SCALE='$scale'"
  eval "D_VAL='$dval'"
}

# ----------------------- parse subcommand ----------------------
if [[ $# -lt 1 ]]; then usage; exit 2; fi
SUBCMD="$1"; shift

# ----------------------- parse global opts ---------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    clean|utility-gen-witness|utility-prover|regulator)
      # user put subcommand after some options; set and move on
      SUBCMD="$1"; shift; break ;;
    --dataset)               DATASET="${2:-}"; shift 2 ;;
    --hyp-test-int)          HYP_TEST_INT="${2:-}"; shift 2 ;;
    --config)                CONFIG_COMBINATION="${2:-}"; shift 2 ;;
    --preloaded-proof-root)  PRELOADED_PROOF_ROOT_INPUT="${2:-}"; shift 2 ;;
    --utility-ip)            UTILITY_IP="${2:-}"; shift 2 ;;
    --utility-port)          UTILITY_PORT="${2:-}"; shift 2 ;;
    --dry-run)               DRY_RUN=1; shift ;;
    -h|--help)               usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
  esac
done

# ---------------- regulator local options ----------------------
if [[ "$SUBCMD" == "regulator" ]]; then
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --proof-type)    PROOF_TYPE="${2:-hypothesis}"; shift 2 ;;
      --time-instance) TIME_INSTANCE="${2:-4}"; shift 2 ;;
      -h|--help)       usage; exit 0 ;;
      *) echo "Unknown regulator option: $1"; usage; exit 2 ;;
    esac
  done
fi

# --------------- derive dataset-specific config ---------------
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

# ------------- extract ZKSNARK_SCALE / D_VAL from config -------------
extract_scale_dval "${CONFIG_COMBINATION}"
if [[ -z "${ZKSNARK_SCALE:-}" || -z "${D_VAL:-}" ]]; then
  echo "ERROR: Could not extract both ZKSNARK_SCALE and D_VAL from: '${CONFIG_COMBINATION}'" >&2
  echo "       Expected both 'scale<number>' and 'DVAL<number>' in the string." >&2
  exit 1
fi
echo "Using ZKSNARK_SCALE=${ZKSNARK_SCALE}, D_VAL=${D_VAL}"

# ---------------- compute PRELOADED_PROOF_ROOT ----------------
if [[ "${PRELOADED_PROOF_ROOT_INPUT}" != "0" ]]; then
  PRELOADED_PROOF_ROOT="/utility/results/proofs/${DATASET_PREFIX}/${CONFIG_COMBINATION}/"
else
  PRELOADED_PROOF_ROOT="none"
fi

# ---------------------- sanity & env prep ----------------------
mkdir -p ./results
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "ERROR: Config file not found: $CONFIG_FILE" >&2
  echo "       Check --config '${CONFIG_COMBINATION}'" >&2
  exit 1
fi
export COMPOSE_PROJECT_NAME="zk_regulator_utility_attack_detection"

# -------------------------- actions ---------------------------
case "$SUBCMD" in
  clean)
    echo "Cleaning docker environment..."
    run "docker compose down -v --remove-orphans"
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
    run "UTILITY_IP='${UTILITY_IP}' UTILITY_PORT='${UTILITY_PORT}' \
         DATASET_PREFIX='${DATASET_PREFIX}' CONFIG_COMBINATION='${CONFIG_COMBINATION}' \
         PROOF_TYPE='${PROOF_TYPE}' TIME_INSTANCE='${TIME_INSTANCE}' \
         docker compose up regulator"
    ;;

  *)
    echo "ERROR: Unknown subcommand '$SUBCMD'"; usage; exit 2 ;;
esac
