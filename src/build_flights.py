"""Convert raw BTS monthly zips into compact Parquet files (one per month).

Keeps the 38 columns we need out of 109, fixes data types, and writes
data/processed/flights/flights_YYYY_MM.parquet. Query them all at once with
DuckDB/pandas via the glob data/processed/flights/*.parquet.

Usage:
    python src/build_flights.py [n_workers]   # default 4 parallel processes
"""
from __future__ import annotations

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bts"
OUT = ROOT / "data" / "processed" / "flights"

STR_COLS = [
    "FlightDate", "Reporting_Airline", "Tail_Number", "Origin", "OriginCityName",
    "OriginState", "Dest", "DestCityName", "DestState", "CRSDepTime", "DepTime",
    "CRSArrTime", "ArrTime", "CancellationCode", "DepTimeBlk", "ArrTimeBlk",
]
NUM_COLS = [
    "Year", "Month", "DayofMonth", "DayOfWeek", "Flight_Number_Reporting_Airline",
    "DepDelay", "DepDel15", "TaxiOut", "TaxiIn", "ArrDelay", "ArrDel15",
    "Cancelled", "Diverted", "CRSElapsedTime", "ActualElapsedTime", "AirTime",
    "Distance", "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
    "LateAircraftDelay",
]
USECOLS = STR_COLS + NUM_COLS


def hhmm(s: pd.Series) -> pd.Series:
    """BTS stores times as 'hhmm' (e.g. '0605', '2400'). Return zero-padded strings."""
    return s.astype("string").str.split(".").str[0].str.zfill(4).where(s.notna())


def convert(zpath: Path) -> Path:
    out = OUT / zpath.with_suffix(".parquet").name.replace("bts_", "flights_")
    if out.exists() and out.stat().st_mtime > zpath.stat().st_mtime:
        print(f"skip  {out.name}")
        return out
    with zipfile.ZipFile(zpath) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(csv_name) as f:
            df = pd.read_csv(f, usecols=USECOLS, dtype={c: "string" for c in STR_COLS},
                             low_memory=False)
    for c in ["CRSDepTime", "DepTime", "CRSArrTime", "ArrTime"]:
        df[c] = hhmm(df[c])
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    for c in ["Year", "Month", "DayofMonth", "DayOfWeek"]:
        df[c] = df[c].astype("int16")
    for c in ["Cancelled", "Diverted"]:
        df[c] = df[c].fillna(0).astype("int8")
    for c in ["DepDel15", "ArrDel15"]:
        df[c] = df[c].astype("Int8")
    # Keep every text column as a plain string so all monthly files share one schema
    # (Parquet dictionary-encodes repeated strings anyway, so files stay small).
    for c in STR_COLS:
        if c != "FlightDate":
            df[c] = df[c].astype("string")
    df["Flight_Number_Reporting_Airline"] = df["Flight_Number_Reporting_Airline"].astype("Int32")  # a few months have blanks
    df = df[USECOLS]
    df.to_parquet(out, index=False, compression="zstd")
    print(f"ok    {out.name}: {len(df):,} rows, {out.stat().st_size / 1e6:.1f} MB", flush=True)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    zips = sorted(RAW.glob("bts_*.zip"))
    if not zips:
        print("no zips found; run src/download_bts.py first")
        return 1
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(convert, zips))
    return 0


if __name__ == "__main__":
    sys.exit(main())
