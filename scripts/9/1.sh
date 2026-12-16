#!/bin/bash

#SBATCH --job-name=my_jobs
#SBATCH --output=job_%A_%a.out
#SBATCH --error=job_%A_%a.err
#SBATCH --array=0-9
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1

folders=(
    "9_rgcn_bond"
    "9_rgcn_degree"
    "9_rgcn_random"
    "9_rgcn_bond_degree_basis"
    "9_rgcn_bond_degree_no_basis"
    "9_rgat_bond_degree_basis"
    "9_rgat_bond_degree_no_basis"
)

folder="${folders[$SLURM_ARRAY_TASK_ID]}"

echo "Running folder: $folder"

srun "$HOME/miniconda3/envs/proj/bin/python" $HOME/P5_1300/src/main.py --folder "$folder"
