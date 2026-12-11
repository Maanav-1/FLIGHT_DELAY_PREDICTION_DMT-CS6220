"""Shared paths and settings for the modelling pipeline."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
SMOKE = os.environ.get("SMOKE") == "1"   # small test run on a few months (see slurm/smoke_test.sbatch)
FLIGHTS_GLOB = (DATA / ("smoke/flights" if SMOKE else "processed/flights") / "*.parquet").as_posix()
WEATHER = DATA / "processed" / "weather_hourly.parquet"
FEATURES = DATA / ("smoke/features" if SMOKE else "features")   # one Parquet file per split
RESULTS = DATA / "smoke/results" if SMOKE else ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = DATA / ("smoke/models" if SMOKE else "models")          # trained models (large, not committed)

# Time-based split (see proposal): history before 2022 is only used to warm up rolling features.
FIRST_YEAR, TRAIN_YEARS, VAL_YEAR, TEST_YEAR = 2022, (2022, 2023, 2024), 2025, 2026
HOLDOUT_DAY_SHARE = 0.25 if SMOKE else 0.05   # random training days held out to measure overfitting
PREDICTION_LEAD_MIN = 120               # we predict 2 hours before scheduled departure
SEED = 6220


def duck(threads: int | None = None, memory_gb: int | None = None):
    """DuckDB connection sized to the Slurm allocation."""
    import duckdb
    con = duckdb.connect()
    threads = threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    con.execute(f"SET threads = {threads}")
    if memory_gb is None and os.environ.get("SLURM_MEM_PER_NODE"):
        memory_gb = int(int(os.environ["SLURM_MEM_PER_NODE"]) / 1024 * 0.75)
    if memory_gb:
        con.execute(f"SET memory_limit = '{memory_gb}GB'")
    tmp = os.environ.get("TMPDIR") or str(DATA / "duckdb_tmp")
    con.execute(f"SET temp_directory = '{tmp}'")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")
    return con
