#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

source $HOME/miniconda3/bin/activate proj
python src/main.py --folder "exp_1"
