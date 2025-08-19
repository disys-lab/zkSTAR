#!/bin/bash
# Number of runs
export TEST_MODE=1
export TRAIN_RATIO=0.0
export FORECAST=1

NUM_RUNS=1

TURN_ON_ZKSNARK=0

if [ "$1" = "ap_05" ]; then
  export LOAD_MODEL=results/P1_all/models/five_var/20241112012039-a813795d-68ce-4d51-8de3-9f47b8e4aa74--128/a813795d-68ce-4d51-8de3-9f47b8e4aa74.pth
  if [ "$2" = "dv" ] || [ "$2" = "all" ]; then
    DVAL_LIST=("128")
    for dv in "${DVAL_LIST[@]}"; do
        export CONFIG_FILE="configs/P1_all/DVAL/exp1_zksnark_DVAL${dv}.yaml"
        ALPHA=1e-4 ZKP_MODE=${TURN_ON_ZKSNARK} DVAL=${dv} python driver.py
    done

  elif [ "$2" = "np" ] || [ "$2" = "all" ]; then
    NP_LIST=("10" "50" "100")
    for np in "${NP_LIST[@]}"; do
        export CONFIG_FILE="configs/P1_all/NP/exp1_zksnark_NP${np}.yaml"
        ALPHA=1e-4 ZKP_MODE=${TURN_ON_ZKSNARK} DVAL=${dv} CHI2_NUM_POINTS=${np} python driver.py
    done
  fi
fi

