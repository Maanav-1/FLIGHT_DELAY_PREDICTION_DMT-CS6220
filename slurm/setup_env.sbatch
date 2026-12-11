#!/bin/bash
#SBATCH --job-name=setup_env
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Creates the project's Python environment on a compute node.
set -euo pipefail
PROJ=/scratch/$USER/cs6220
cd "$PROJ"
echo "node: $(hostname)  start: $(date)"
echo "--- internet check"
curl -sS -m 20 -o /dev/null -w "transtats %{http_code}\n" https://www.transtats.bts.gov/ || echo "transtats unreachable"
curl -sS -m 20 -o /dev/null -w "pypi %{http_code}\n" https://pypi.org/simple/ || echo "pypi unreachable"
module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ ! -x "$PROJ/env/bin/python" ]; then
  conda create -y -q -p "$PROJ/env" --override-channels -c conda-forge python=3.11
fi
conda activate "$PROJ/env"
pip install -q --upgrade pip
pip install -q -r requirements.txt
python - <<'PY'
import pandas, pyarrow, duckdb, sklearn, lightgbm, matplotlib, airportsdata, holidays
print("pandas", pandas.__version__, "| pyarrow", pyarrow.__version__, "| duckdb", duckdb.__version__,
      "| sklearn", sklearn.__version__, "| lightgbm", lightgbm.__version__)
a = airportsdata.load("IATA"); print("airportsdata IATA entries:", len(a))
PY
echo "done: $(date)"
