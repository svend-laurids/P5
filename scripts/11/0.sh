#!/bin/bash

#SBATCH --job-name=my_jobs
#SBATCH --output=job_%A_%a.out
#SBATCH --error=job_%A_%a.err
#SBATCH --array=0-7
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1

folders=(
    "11_film_bond"
    "11_film_degree"
    "11_film_random"
    "11_film_bond_degree_basis"
    "11_film_bond_degree_no_basis"
    "11_rgat_bond"
    "11_rgat_degree"
    "11_rgat_random"
)

folder="${folders[$SLURM_ARRAY_TASK_ID]}"

echo "Running folder: $folder"

srun "$HOME/miniconda3/envs/proj/bin/python" $HOME/P5_1300/src/main.py --folder "$folder"
