#!/bin/bash
#SBATCH --job-name=outliers
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
python src/outliers.py
