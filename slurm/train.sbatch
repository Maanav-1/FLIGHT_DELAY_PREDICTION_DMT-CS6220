#!/bin/bash
#SBATCH --partition=short
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch -J train_<model> -c <cpus> --mem=<mem> -t <time> slurm/train.sbatch <model>
source slurm/common.sh
python src/train_models.py "$1"
