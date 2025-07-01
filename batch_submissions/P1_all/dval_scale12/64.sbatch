#!/bin/bash
#SBATCH -p bullet
#SBATCH -t 24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --output=zkSNARK-dval-scale12-64-%x.%j.out
#SBATCH --error=zkSNARK-dval-scale12-64-%x.%j.err
#SBATCH --mem=190000
#SBATCH --mail-user=paritosh.ramanan@okstate.edu
#SBATCH --mail-type=end

module load anaconda3/2021.05
cd /home/pramanan/NLKFLSTM_zkSNARK/
export RAYON_NUM_THREADS=32
export TEST_MODE=1
export TRAIN_RATIO=0.0
export FORECAST=1
export LOAD_MODEL=results/P1_all/models/five_var/20241112012039-a813795d-68ce-4d51-8de3-9f47b8e4aa74--128/a813795d-68ce-4d51-8de3-9f47b8e4aa74.pth
export CONFIG_FILE=configs/P1_all/dval_scale12/exp1_zksnark_DVAL64.yaml
export PYTHONUNBUFFERED=1
ZKSNARK_SCALE=12 D_VAL=64 HYP_TEST_INT=64 RUST_BACKTRACE=1 RUST_LOG=debug PYTHONWARNINGS="ignore" ZKP_MODE=1 ALPHA=5e-3 python -u driver.py