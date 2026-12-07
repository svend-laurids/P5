#!/bin/bash

#SBATCH --job-name=my_jobs
#SBATCH --output=job_%A_%a.out
#SBATCH --error=job_%A_%a.err
#SBATCH --array=0-7

folders=(
    "0_film_bond"
    "0_film_degree"
    "0_film_random"
    "0_film_bond_degree_basis"
    "0_film_bond_degree_no_basis"
    "0_rgat_bond"
    "0_rgat_degree"
    "0_rgat_random"
)

folder="${folders[$SLURM_ARRAY_TASK_ID]}"

echo "Running folder: $folder"

python $HOME/P5/src/main.py --folder "$folder"
