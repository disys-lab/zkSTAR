#!/bin/bash
#SBATCH -p bullet
#SBATCH -t 1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mail-user=paritosh.ramanan@okstate.edu
#SBATCH --mail-type=end

conda activate mpienv38
export PYTHONPATH=$PYTHONPATH:/opt/anaconda3/2021.05/lib/python3.8/site-packages
#module load anaconda3/2021.05
cd /home/pramanan/NLKFLSTM/
#echo "/home/pramanan/NLKFLSTM"
CONFIG_FILE=/home/pramanan/NLKFLSTM/configs/P1_TC.yaml python /home/pramanan/NLKFLSTM/driver.py