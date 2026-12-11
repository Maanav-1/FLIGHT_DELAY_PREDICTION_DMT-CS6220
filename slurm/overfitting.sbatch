#!/bin/bash
#SBATCH --job-name=overfitting
#SBATCH --partition=short
#SBATCH --cpus-per-task=28
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
python src/overfitting.py
