#!/bin/bash
# Submit the full pipeline with dependencies (run on the login node: it only calls sbatch).
# Sizes are chosen to fit common nodes so jobs start quickly; the feature build fits the 1-hour sharing partition.
set -euo pipefail
cd /scratch/$USER/cs6220
dep=${1:+--dependency=afterok:$1}
F=$(sbatch --parsable $dep -p sharing -c 16 --mem=64G -t 01:00:00 slurm/build_features.sbatch)
B=$(sbatch --parsable --dependency=afterok:$F -p sharing -J train_baselines -c 8 --mem=48G -t 01:00:00 slurm/train.sbatch baselines)
L=$(sbatch --parsable --dependency=afterok:$F -J train_logreg -c 16 --mem=64G -t 12:00:00 slurm/train.sbatch logreg)
R=$(sbatch --parsable --dependency=afterok:$F -J train_rf     -c 16 --mem=80G -t 24:00:00 slurm/train.sbatch rf)
G=$(sbatch --parsable --dependency=afterok:$F -J train_lgbm   -c 16 --mem=80G -t 24:00:00 slurm/train.sbatch lgbm)
O=$(sbatch --parsable --dependency=afterok:$G -c 16 --mem=80G slurm/overfitting.sbatch)
A=$(sbatch --parsable --dependency=afterok:$G -c 16 --mem=80G slurm/ablation.sbatch)
E=$(sbatch --parsable --dependency=afterok:$B:$L:$R:$G -c 16 --mem=80G slurm/evaluate.sbatch)
echo "features=$F baselines=$B logreg=$L rf=$R lgbm=$G overfitting=$O ablation=$A evaluate=$E"
