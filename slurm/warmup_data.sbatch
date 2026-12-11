#!/bin/bash
#SBATCH --job-name=warmup_data
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Downloads Oct-Dec 2021 flights: used only to warm up the 90-day history features for early 2022.
source slurm/common.sh
python src/download_bts.py --start 2021-10 --end 2021-12 --workers 3
python src/build_flights.py 3
ls -la data/processed/flights | head -6
