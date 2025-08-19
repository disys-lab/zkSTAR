#!/bin/bash

extract_scale_dval() {
    s="$1"
    scale=$(echo "$s" | sed -n 's/.*[Ss][Cc][Aa][Ll][Ee]\([0-9][0-9]*\).*/\1/p')
    dval=$(echo "$s" | sed -n 's/.*[Dd][Vv][Aa][Ll]\([0-9][0-9]*\).*/\1/p')

    eval "ZKSNARK_SCALE='$scale'"
    eval "D_VAL='$dval'"
}

command=$1
#bash docker-quickstart clean && bash docker-quickstart.sh utility-gen-witness hai 64 dval_scale12/DVAL16 1
#dataset to be used, either hai or ornl-ps
dataset=$2
HYP_TEST_INT=${3:-64}
config_combination=${4:-"dval_scale12/DVAL16"}
preloaded_proof_root=${5:-0}

#only used for regulator
proof_type=${6:-"prediction"}
time_instance=${7:-4}


#to be used only when just cleaning is needed
if [ "$command" = "clean" ]; then
  #remove all existing containers
  yes | UTILITY_IP=${UTILITY_IP} UTILITY_PORT=${UTILITY_PORT} PVV_MODE=${pvv} CRV_MODE=${crv} docker compose down -v regulator
  yes | UTILITY_IP=${UTILITY_IP} UTILITY_PORT=${UTILITY_PORT} PVV_MODE=${pvv} CRV_MODE=${crv} docker compose down -v utility-hai
  yes | UTILITY_IP=${UTILITY_IP} UTILITY_PORT=${UTILITY_PORT} PVV_MODE=${pvv} CRV_MODE=${crv} docker compose down -v utility-ornl-ps
  yes | UTILITY_IP=${UTILITY_IP} UTILITY_PORT=${UTILITY_PORT} PVV_MODE=${pvv} CRV_MODE=${crv} docker compose down -v utility-metrics-snapshot
  echo "Finished container cleanup/removal attempts"
  exit;
fi


extract_scale_dval "${config_combination}"

# Check for missing values
if [ -z "$ZKSNARK_SCALE" ] || [ -z "$D_VAL" ]; then
    echo "ERROR: Could not extract both ZKSNARK_SCALE and D_VAL from input: '$s'"
    echo "       Expected format containing 'scale<number>' and 'DVAL<number>'."
    echo "       Eg:{dval/cc}_'scale<number>'/'DVAL<number>' or {scale}_'DVAL<number>'/'scale<number>'"
    exit 1
fi

echo "ZKSNARK_SCALE=${ZKSNARK_SCALE} and D_VAL=${D_VAL}"


export COMPOSE_PROJECT_NAME=zk_regulator_utility_attack_detection

#create a directory locally to store results
mkdir -p ./results

#this indicates where the regulator container is hosted.
#change this if you need to change configuration of the system
UTILITY_IP="localhost"
UTILITY_PORT=5002

if [ "$dataset" = "hai" ]; then
  LOAD_MODEL="models/P1_all/models/five_var/20241112012039-a813795d-68ce-4d51-8de3-9f47b8e4aa74--128/a813795d-68ce-4d51-8de3-9f47b8e4aa74.pth"
  DATASET_PREFIX="P1_all"
  ALPHA=5e-3
  CONFIG_FILE="configs_container_qs/P1_all/${config_combination}.yaml"
elif [ "$dataset" = "ornl-ps" ]; then
  LOAD_MODEL="models/ps_attack/models/20250410053305-608f20e7-cbda-48f9-945f-aac13049d32d--128/608f20e7-cbda-48f9-945f-aac13049d32d.pth"
  DATASET_PREFIX="ps_attack"
  ALPHA=2e-2
  CONFIG_FILE="configs_container_qs/ps_attack/${config_combination}.yaml"
else
  echo "Invalid dataset case: $dataset"
fi

if [ "$preloaded_proof_root" != 0 ]; then
  PRELOADED_PROOF_ROOT="/utility/results/proofs/${DATASET_PREFIX}/${config_combination}/"
else
  PRELOADED_PROOF_ROOT="none"
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE" >&2
    echo "       Please check that config_combination is correct: '$config_combination'" >&2
    exit 1
fi

if [ "$command" = "utility-gen-witness" ]; then
  echo "Generating utility witnesses for dataset=${dataset}"

  #bring up the regulator
  LOAD_MODEL=${LOAD_MODEL} CONFIG_FILE=${CONFIG_FILE} ALPHA=${ALPHA} ZKSNARK_SCALE=${ZKSNARK_SCALE} D_VAL=${D_VAL} \
  HYP_TEST_INT=${HYP_TEST_INT} PRELOADED_PROOF_ROOT=${PRELOADED_PROOF_ROOT} UTILITY_IP=${UTILITY_IP} UTILITY_PORT=${UTILITY_PORT} \
  docker compose up utility-gen-witness
  echo "Finished generating utility witnesses for dataset=${dataset}"
fi

if [ "$command" = "utility-prover" ]; then
  echo "Bringing up the utility service for dataset=${dataset} for utility hosted @ ${UTILITY_IP}:${UTILITY_PORT}"
  #bring up the utility
  LOAD_MODEL=${LOAD_MODEL} CONFIG_FILE=${CONFIG_FILE} ALPHA=${ALPHA} ZKSNARK_SCALE=${ZKSNARK_SCALE} D_VAL=${D_VAL} \
  HYP_TEST_INT=${HYP_TEST_INT} PRELOADED_PROOF_ROOT=${PRELOADED_PROOF_ROOT} UTILITY_IP=${UTILITY_IP} UTILITY_PORT=${UTILITY_PORT} \
  docker compose up -d utility-prover
  echo "Utility prover up"
fi

if [ "$command" = "regulator" ]; then
  #bring up the regulator
  UTILITY_IP=${UTILITY_IP} UTILITY_PORT=${UTILITY_PORT} ${DATASET_PREFIX} ${CONFIG_COMBINATION} ${PROOF_TYPE} 4  docker compose up regulator
fi



#if you want to run any other combination you can run the following
#PVV_MODE=${pvv} CRV_MODE=${crv} CONFIG_FILE=/path/to/config/ EPSILON_COV=<ec_value> \
#EPSILON_R=<er_value> GAMMA_COV=<gc_value> GAMMA_R=<gr_value> docker-compose up utility-${dataset}


# you can also capture and store regulatory system metrics and plots at intermittent windows using the following command
#UTILITY_IP=${REGULATOR_IP} UTILITY_PORT=${UTILITY_PORT} docker compose up regulator-metrics-snapshot