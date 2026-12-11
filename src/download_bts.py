"""Download BTS "Reporting Carrier On-Time Performance" monthly files.

Source: U.S. Bureau of Transportation Statistics (TranStats), public domain.
Each month is a pre-zipped CSV (~30 MB zipped) with ~110 columns.

Usage:
    python src/download_bts.py --start 2022-01 --end 2026-08
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = ("https://www.transtats.bts.gov/PREZIP/"
       "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "bts"


def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def fetch(y: int, m: int, retries: int = 3) -> Path:
    dest = OUT_DIR / f"bts_{y}_{m:02d}.zip"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"skip  {dest.name} (exists)")
        return dest
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(URL.format(y=y, m=m),
                                 headers={"User-Agent": "Mozilla/5.0 (course-project downloader)"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            print(f"ok    {dest.name} {dest.stat().st_size / 1e6:.1f} MB", flush=True)
            return dest
        except Exception as e:  # network hiccups: retry with backoff
            print(f"retry {y}-{m:02d} attempt {attempt}: {e}", flush=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"failed to download {y}-{m:02d}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01")
    ap.add_argument("--end", default="2026-08")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel downloads (server is slow per connection; keep small)")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, y, m): f"{y}-{m:02d}" for y, m in months(args.start, args.end)}
        for fut in as_completed(futures):
            try:
                fut.result()
            except RuntimeError as e:
                print(e, flush=True)
                failed.append(futures[fut])
    print("FAILED:", sorted(failed) if failed else "none")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
