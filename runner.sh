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

#
#if [ "$1" = "ps_attack" ]; then
#  export LOAD_MODEL=results/ps_attack/models/20250410053305-608f20e7-cbda-48f9-945f-aac13049d32d--128/608f20e7-cbda-48f9-945f-aac13049d32d.pth
#  if [ "$2" = "ec" ] || [ "$2" = "all" ]; then
#    # List of alpha values to sweep
#    EC_LIST=("5e1" "5e2")
#
#    for ec in "${EC_LIST[@]}"; do
#        export CONFIG_FILE="configs/ps_attack/ec/exp1_ps_attack_ec${ec}.yaml"
#        # Run loop
#        for i in $(seq 1 $NUM_RUNS); do
#            echo "Running experiment $i..."
#            NORMAL_PLOT=1 Y_COV_PLOT=0 EPSILON_COV=${ec} EPSILON_R=1e-3 GAMMA_COV=1e-2 GAMMA_R=1e-2 ALPHA=1e-2 python driver.py
#        done
#    done
#
##  elif [ "$2" = "er" ] || [ "$2" = "all" ]; then
##    # List of alpha values to sweep
##    # EC_LIST=("1e1" "1e2" "5e1" "1e3" )
##    ER_LIST=("1" "1e-1" "1e-3")
##    for er in "${ER_LIST[@]}"; do
##        export CONFIG_FILE="configs/ps_attack/er/exp1_ps_attack_er${er}.yaml"
##        # Run loop
##        for i in $(seq 1 $NUM_RUNS); do
##            echo "Running experiment $i..."
##            NORMAL_PLOT=1 Y_COV_PLOT=0 EPSILON_COV=1e2 EPSILON_R=${er} GAMMA_COV=1e-2 GAMMA_R=1e-2 ALPHA=1e-2 python driver.py
##        done
##    done
#
#  elif [ "$2" = "gc" ] || [ "$2" = "all" ]; then
#    # List of gamma_cov values to sweep
#    GC_LIST=("1e-1" "1e-3" "1e-4")
#
#    for gc in "${GC_LIST[@]}"; do
#        export CONFIG_FILE="configs/ps_attack/gc/exp1_ps_attack_gc${gc}.yaml"
#        # Run loop
#        for i in $(seq 1 $NUM_RUNS); do
#            echo "Running experiment $i..."
#            NORMAL_PLOT=1 Y_COV_PLOT=0 EPSILON_COV=1e2 EPSILON_R=1e-3 GAMMA_COV=${gc} GAMMA_R=1e-2 ALPHA=1e-2 python driver.py
#        done
#    done
#
#  elif [ "$2" = "gr" ] || [ "$2" = "all" ]; then
#    # List of gamma_cov values to sweep
#    GR_LIST=("1e-1" "1e-3" "1e-4")
#
#    for gr in "${GR_LIST[@]}"; do
#        export CONFIG_FILE="configs/ps_attack/gr/exp1_ps_attack_gr${gr}.yaml"
#        # Run loop
#        for i in $(seq 1 $NUM_RUNS); do
#            echo "Running experiment $i..."
#            NORMAL_PLOT=1 Y_COV_PLOT=0 EPSILON_COV=1e2 EPSILON_R=1e-3 GAMMA_COV=1e-2 GAMMA_R=${gr} ALPHA=1e-2 python driver.py
#        done
#    done
#  fi
#fi