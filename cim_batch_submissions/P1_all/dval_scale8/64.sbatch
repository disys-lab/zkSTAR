#!/bin/bash
#SBATCH -p batch
#SBATCH -t 24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --output=zkSNARK-dval-scale8-64-%x.%j.out
#SBATCH --error=zkSNARK-dval-scale8-64-%x.%j.err
#SBATCH --mem=190000
#SBATCH --mail-user=paritosh.ramanan@okstate.edu
#SBATCH --mail-type=end
#SBATCH --account=sa-pi1-pramanan

module load evo2/0.6.0
export GEN_PREDICTION_PROOFS=0
export GEN_HYPOTHESIS_PROOFS=0
export PYTHONPATH="/scratch/$USER/py_pkgs:${PYTHONPATH}"

cd /home/pramanan/NLKFLSTM_zkSNARK/
export RAYON_NUM_THREADS=32
export TEST_MODE=1
export TRAIN_RATIO=0.0
export FORECAST=1
export PYTHONPATH="$HOME/.local/lib/python3.8/site-packages:${PYTHONPATH}"
export LOAD_MODEL=results/P1_all/models/five_var/20241112012039-a813795d-68ce-4d51-8de3-9f47b8e4aa74--128/a813795d-68ce-4d51-8de3-9f47b8e4aa74.pth
export CONFIG_FILE=configs/P1_all/dval_scale8/exp1_zksnark_DVAL64.yaml
export PYTHONUNBUFFERED=1
ZKSNARK_SCALE=8 D_VAL=64 HYP_TEST_INT=64 RUST_BACKTRACE=1 RUST_LOG=debug PYTHONWARNINGS="ignore" ZKP_MODE=1 ALPHA=5e-2 python -u driver.py