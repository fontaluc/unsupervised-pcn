#!/bin/sh
### General options
### –- specify queue --
#SBATCH -C sirocco
### -- set the job Name --
#SBATCH -J train_two_layers
### -- set the job array --
#SBATCH --array=1-9
### -- ask for number of cores (default: 1) --
#SBATCH -n 1
### -- Select the resources: 1 gpu in exclusive process mode --
#SBATCH --exclusive
### -- set walltime limit: j-h:m:s
#SBATCH --time 1-0:0:0
### -- Specify the output and error file. %A_%a is the job-id --
### -- -o and -e mean append, -oo and -eo mean overwrite --
#SBATCH -o /beegfs/lfontain/unsupervised-pcn/outputs/logs/train_two_layers_%A_%a.out
#SBATCH -e /beegfs/lfontain/unsupervised-pcn/outputs/logs/train_two_layers_%A_%a.err
# -- end of Slurm options --

# Initialize environment modules (module command is not loaded by default in some nodes)
source /etc/profile
source /beegfs/lfontain/miniforge3/bin/activate

# Load modules
module load cuda-toolkit/12.9.1

conda activate torch_env

seeds=(0 1 2)
N_ec=(2000 1500 1000)
N=${#N_ec[@]}

# compute seed index (tasks 1-3 -> 0, 4-6 -> 1, 7-9 -> 2)
seed_index=$(( (SLURM_ARRAY_TASK_ID - 1) / $N ))
seed=${seeds[$seed_index]}

n_index=$(( (SLURM_ARRAY_TASK_ID - 1) % $N ))
n_ec=${N_ec[$n_index]}

srun python /beegfs/lfontain/unsupervised-pcn/src/pcn/train_PC.py --dataset="cifar10" --n_ec=$n_ec --n_vc=2000 --seed=$seed --scheduler