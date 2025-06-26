#!/bin/bash
#SBATCH -p batch
#SBATCH -t 12:00:00
#SBATCH --nodes=10
#SBATCH --cores-per-socket=16
#SBATCH --ntasks-per-node=2
#SBATCH --output=exp1_config2_dist_lbptt_128-%x.%j.out
#SBATCH --error=exp1_config2_dist_lbptt_128-%x.%j.err
#SBATCH --ntasks-per-node=10
#SBATCH --mail-user=h_m_mohaimanul.islam@okstate.edu
#SBATCH --mail-type=end

# Load necessary modules and activate the environment
module load openmpi-2.0/gcc
source activate mpienv38  # Activate the conda environment

# Export environment variables
export DIST_TRAIN=1
export SCRATCH_DIR=/scratch/onto/
export DIAG_COV=2
export CONFIG_FILE=./configs/P3_all/lookback_bptt/128.yaml
export NUM_THREADS=16


# export LOAD_MODEL=results/P1_all/20241112002547-2b68e2e2-0dde-437f-9859-92bc8ed32d11--128/2b68e2e2-0dde-437f-9859-92bc8ed32d11.pth
# export TEST_MODE=1
# export TRAIN_RATIO=0.0
# export DIAG_COV=2
# export ALPHA=1e-3
# export CONFIG_FILE=configs/P1_all/exp1_config1_ap25.yaml
# export D_VAL=128
# export FORECAST=1
# export Privacy_budget=1 export Sigma=.8
# python driver.py


# Run the Python script with MPI
mpiexec -n 10 -npersocket 1 python driver.py

