#!/bin/bash
#SBATCH --job-name=smoke_test
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# End-to-end test of the whole pipeline on 4 months (one per split) with tiny model samples.
source slurm/common.sh
export SMOKE=1
rm -rf data/smoke && mkdir -p data/smoke/flights
for m in 2021_12 2022_01 2025_01 2026_01; do ln -sf "$PROJ/data/processed/flights/flights_$m.parquet" data/smoke/flights/; done
python src/build_features.py
for m in baselines logreg rf lgbm; do python src/train_models.py $m; done
python src/overfitting.py
python src/ablation.py
python src/evaluate.py
echo "SMOKE TEST PASSED"
