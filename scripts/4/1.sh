#!/bin/bash

#SBATCH --job-name=my_jobs
#SBATCH --output=job_%A_%a.out
#SBATCH --error=job_%A_%a.err
#SBATCH --array=0-7
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1

folders=(
    "4_rgcn_bond"
    "4_rgcn_degree"
    "4_rgcn_random"
    "4_rgcn_bond_degree_basis"
    "4_rgcn_bond_degree_no_basis"
    "4_rgat_bond_degree_basis"
    "4_rgat_bond_degree_no_basis"
)

folder="${folders[$SLURM_ARRAY_TASK_ID]}"

echo "Running folder: $folder"

srun "$HOME/miniconda3/envs/proj/bin/python" $HOME/P5_1300/src/main.py --folder "$folder"
