#!/bin/bash
#SBATCH -p batch
#SBATCH -t 24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --output=ps_attack_zksnark-scale-DVAL1-DVAL1-8-%x.%j.out
#SBATCH --error=ps_attack_zksnark-scale-DVAL1-DVAL1-8-%x.%j.err
#SBATCH --mem=80000
#SBATCH --mail-user=paritosh.ramanan@okstate.edu
#SBATCH --mail-type=end
#SBATCH --account=sa-pi1-pramanan

module load evo2/0.6.0

export PYTHONPATH="/scratch/$USER/py_pkgs:${PYTHONPATH}"
cd /home/pramanan/NLKFLSTM_zkSNARK/
export RAYON_NUM_THREADS=32
export TEST_MODE=1
export TRAIN_RATIO=0.0
export FORECAST=1
export LOAD_MODEL=results/ps_attack/models/20250410053305-608f20e7-cbda-48f9-945f-aac13049d32d--128/608f20e7-cbda-48f9-945f-aac13049d32d.pth
export CONFIG_FILE=configs/ps_attack/scale_DVAL1/exp1_zksnark_scale8_sbatch.yaml
export PYTHONUNBUFFERED=1
export GEN_PREDICTION_PROOFS=1
export GEN_HYPOTHESIS_PROOFS=1
ZKSNARK_SCALE=8 D_VAL=1 HYP_TEST_INT=64 RUST_BACKTRACE=1 RUST_LOG=debug PYTHONWARNINGS="ignore" ZKP_MODE=1 ALPHA=5e-2 python -u driver.py