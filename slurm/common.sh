# Sourced by every job: project path, Python environment, thread settings.
set -euo pipefail
export PROJ=/scratch/$USER/cs6220
cd "$PROJ"
module load miniconda3/25.9.1 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PROJ/env"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export TMPDIR=/scratch/$USER/cs6220/tmp/${SLURM_JOB_ID:-local}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
echo "job ${SLURM_JOB_ID:-?} on $(hostname) | ${SLURM_CPUS_PER_TASK:-?} cpus | mem ${SLURM_MEM_PER_NODE:-?} MB | $(date)"
