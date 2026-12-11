#!/bin/bash
#SBATCH --job-name=build_features
#SBATCH --partition=short
#SBATCH --cpus-per-task=28
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
python src/build_features.py
