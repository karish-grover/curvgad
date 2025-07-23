#!/bin/bash
#SBATCH --job-name=karish_curvgad
#SBATCH --output=runs/ablation_run.out
#SBATCH --error=runs/ablation_run.err
#SBATCH --partition=mld
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=2-00:00:00

# Your job commands go here
python benchmark.py --K 7 --manifold_config H32S32E32 --lr 0.01 --use_autoencoder --optimizer riemannian_adam --datasets 0-7  --models CurvGAD --trials 1