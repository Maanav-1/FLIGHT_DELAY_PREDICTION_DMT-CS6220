"""Download hourly airport weather (ASOS/METAR) from the Iowa Environmental Mesonet
and build data/processed/weather_hourly.parquet.

Source: Iowa Environmental Mesonet (IEM), Iowa State University
    https://mesonet.agron.iastate.edu/request/download.phtml
    CGI: https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py  (docs: ?help)

Usage (from the project root):
    python src/download_weather.py              # download (resumable) + build
    python src/download_weather.py --download-only
    python src/download_weather.py --build-only
    python src/download_weather.py --airports ATL ORD

Raw files: data/raw/weather/<IATA>_<YEAR>.csv.gz  (one request per station-year,
sequential, with a pause between requests; existing files are skipped).
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "weather"
OUT_PATH = ROOT / "data" / "processed" / "weather_hourly.parquet"

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
USER_AGENT = "academic-course-project-weather-fetch/1.0 (python-requests)"

AIRPORTS = (
    "ATL DFW DEN ORD LAX CLT LAS PHX MCO SEA MIA IAH JFK SFO EWR FLL MSP BOS DTW LGA "
    "PHL SLC BWI DCA SAN IAD TPA BNA AUS MDW HNL DAL PDX STL HOU SMF MSY RDU SJC SNA "
    "MCI OAK SAT RSW CLE IND PIT CVG CMH SJU"
).split()

# IEM keys CONUS ASOS sites by the 3-letter FAA id (no leading K). Non-CONUS sites use
# the ICAO id: Honolulu = PHNL (HI_ASOS network), San Juan = TJSJ (PR_ASOS network).
IEM_STATION = {a: a for a in AIRPORTS}
IEM_STATION.update({"HNL": "PHNL", "SJU": "TJSJ"})

START = pd.Timestamp("2022-01-01")
END = pd.Timestamp("2026-09-01")  # exclusive (data through 2026-08-31 23:59 UTC)

FIELDS = [
    "tmpf", "dwpf", "sknt", "gust", "vsby", "p01i",
    "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4", "wxcodes",
]
SLEEP_S = 3.0          # pause between requests (IEM enforces a 1 s per-IP throttle)
MAX_RETRIES = 6


# --------------------------------------------------------------------------- download
def year_windows():
    for year in range(START.year, END.year + 1):
        sts = max(START, pd.Timestamp(f"{year}-01-01"))
        ets = min(END, pd.Timestamp(f"{year + 1}-01-01"))
        if sts < ets:
            yield year, sts, ets


def fetch(session: requests.Session, station: str, sts: pd.Timestamp, ets: pd.Timestamp) -> bytes:
    params = {
        "station": station,
        "data": ",".join(FIELDS),
        "sts": sts.strftime("%Y-%m-%dT%H:%MZ"),
        "ets": ets.strftime("%Y-%m-%dT%H:%MZ"),
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "elev": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
        "report_type": "3,4",  # routine + specials (METAR & SPECI); excludes HFMETAR
    }
    delay = 10.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(IEM_URL, params=params, timeout=300)
        except requests.RequestException as exc:
            print(f"    network error ({exc}); retry {attempt}/{MAX_RETRIES} in {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 200 and r.content.startswith(b"station,valid"):
            return r.content
        if r.status_code in (429, 503, 502, 504) or r.status_code >= 500:
            print(f"    HTTP {r.status_code}; retry {attempt}/{MAX_RETRIES} in {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay *= 2
            continue
        raise RuntimeError(f"Unexpected response for {station}: HTTP {r.status_code}: {r.text[:300]!r}")
    raise RuntimeError(f"Giving up on {station} {sts.date()}..{ets.date()} after {MAX_RETRIES} attempts")


def download(airports: list[str]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    first = True
    for apt in airports:
        station = IEM_STATION[apt]
        for year, sts, ets in year_windows():
            path = RAW_DIR / f"{apt}_{year}.csv.gz"
            if path.exists() and path.stat().st_size > 0:
                continue
            if not first:
                time.sleep(SLEEP_S)
            first = False
            t0 = time.time()
            content = fetch(session, station, sts, ets)
            nrows = content.count(b"\n") - 1
            tmp = path.with_suffix(".gz.part")
            with gzip.open(tmp, "wb") as fh:
                fh.write(content)
            tmp.replace(path)
            print(f"  {apt} ({station}) {year}: {nrows:,} obs, {len(content)/1e6:.1f} MB raw, "
                  f"{time.time()-t0:.1f}s", flush=True)
            if nrows <= 0:
                print(f"    WARNING: no observations returned for {apt} {year}", flush=True)


# --------------------------------------------------------------------------- build
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")  # "M" (missing) and "" -> NaN


def _wx_flag(wx: pd.Series, *tokens: str) -> pd.Series:
    pat = "|".join(tokens)
    return wx.str.contains(pat, regex=True, na=False)


def parse_raw(path: Path, apt: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, compression="gzip")
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=df.index)
    out["airport"] = apt
    out["valid"] = pd.to_datetime(df["valid"], format="%Y-%m-%d %H:%M")
    out["temp_f"] = _num(df["tmpf"])
    out["dewpoint_f"] = _num(df["dwpf"])
    out["wind_kt"] = _num(df["sknt"])
    out["gust_kt"] = _num(df["gust"])
    out["visibility_mi"] = _num(df["vsby"])
    # p01i: 'T' = trace -> 0.0001 in; 'M' = missing
    out["precip_in"] = _num(df["p01i"].replace({"T": "0.0001"}))

    # Light range QC (IEM applies very little QC; a few METAR decode errors exist,
    # e.g. 170 kt wind, 250 kt gust, 106 mi visibility, 256000 ft cloud base).
    out.loc[out["wind_kt"] > 100, "wind_kt"] = np.nan
    out.loc[out["gust_kt"] > 150, "gust_kt"] = np.nan
    out["visibility_mi"] = out["visibility_mi"].clip(upper=10.0)  # US METAR caps at 10 SM

    # Ceiling: lowest BKN/OVC/VV layer. Within the hourly aggregation we need to tell
    # "sky reported, no ceiling" (unlimited, encoded +inf here) from "sky not reported"
    # (NaN, skipped when picking the last valid report in the hour).
    cover = np.stack([df[f"skyc{i}"].str.strip().to_numpy() for i in range(1, 5)], axis=1)
    hgt = np.stack([_num(df[f"skyl{i}"]).to_numpy(dtype=float) for i in range(1, 5)], axis=1)
    hgt[hgt > 50000] = np.nan  # implausible layer heights (decode errors) -> ignored
    is_ceil = np.isin(cover, ["BKN", "OVC", "VV"]) & ~np.isnan(hgt)
    ceil = np.where(is_ceil, hgt, np.inf).min(axis=1)
    sky_reported = (~np.isin(cover, ["M", ""])).any(axis=1)
    out["ceiling_ft"] = np.where(sky_reported, ceil, np.nan)

    wx = df["wxcodes"].where(df["wxcodes"] != "M", "").str.upper()
    out["thunder"] = _wx_flag(wx, "TS")                     # TS, TSRA, VCTS, ...
    out["snow"] = _wx_flag(wx, "SN", "SG")                  # SN, SHSN, BLSN, SG
    out["freezing"] = _wx_flag(wx, "FZ", "PL", "IC")        # FZRA, FZDZ, FZFG, ice pellets, ice crystals
    out["fog_mist"] = _wx_flag(wx, "FG", "BR")              # FG, FZFG, BCFG, BR
    out["rain"] = _wx_flag(wx, "RA", "DZ")                  # RA, SHRA, TSRA, FZRA, DZ
    return out


STATE_COLS = ["temp_f", "dewpoint_f", "wind_kt", "visibility_mi", "ceiling_ft"]
MAX_COLS = ["precip_in", "gust_kt", "thunder", "snow", "freezing", "fog_mist", "rain"]
OUT_COLS = ["airport", "hour_utc", "temp_f", "dewpoint_f", "wind_kt", "gust_kt",
            "visibility_mi", "precip_in", "ceiling_ft",
            "thunder", "snow", "freezing", "fog_mist", "rain"]


def hourly(obs: pd.DataFrame) -> pd.DataFrame:
    obs = obs[(obs["valid"] >= START) & (obs["valid"] < END)]
    obs = obs.sort_values("valid", kind="stable")
    obs["hour_utc"] = obs["valid"].dt.floor("h")
    g = obs.groupby(["airport", "hour_utc"], sort=True)
    state = g[STATE_COLS].last()            # last non-missing report in the hour (:00-:59)
    mx = g[MAX_COLS].max()
    h = state.join(mx).reset_index()
    h["ceiling_ft"] = h["ceiling_ft"].replace(np.inf, np.nan)  # no ceiling -> NaN (unlimited)
    for c in ["temp_f", "dewpoint_f", "wind_kt", "gust_kt", "visibility_mi", "precip_in", "ceiling_ft"]:
        h[c] = h[c].astype("float32")
    for c in ["thunder", "snow", "freezing", "fog_mist", "rain"]:
        h[c] = h[c].astype(bool)
    return h[OUT_COLS]


def build(airports: list[str]) -> pd.DataFrame:
    parts = []
    for apt in airports:
        files = sorted(RAW_DIR.glob(f"{apt}_*.csv.gz"))
        if not files:
            print(f"  WARNING: no raw files for {apt}")
            continue
        obs = pd.concat([parse_raw(f, apt) for f in files], ignore_index=True)
        if obs.empty:
            print(f"  WARNING: no observations for {apt}")
            continue
        parts.append(hourly(obs))
        print(f"  built {apt}: {len(parts[-1]):,} hours from {len(obs):,} obs", flush=True)
    h = pd.concat(parts, ignore_index=True)
    h["hour_utc"] = h["hour_utc"].astype("datetime64[us]")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    h.to_parquet(OUT_PATH, index=False, compression="zstd")
    print(f"Wrote {OUT_PATH} ({len(h):,} rows, {OUT_PATH.stat().st_size/1e6:.1f} MB)")
    return h


# --------------------------------------------------------------------------- validate
def validate(h: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    print("\n=== Date range ===")
    print(h["hour_utc"].min(), "->", h["hour_utc"].max())
    print("\n=== Rows per airport ===")
    print(h.groupby("airport").size().sort_values().to_string())

    years = range(START.year, END.year + 1)
    expected = {y: int((min(END, pd.Timestamp(f"{y+1}-01-01")) - max(START, pd.Timestamp(f"{y}-01-01")))
                       / pd.Timedelta(hours=1)) for y in years}
    cov = (h.assign(year=h["hour_utc"].dt.year)
             .groupby(["airport", "year"]).size().unstack("year").reindex(columns=list(years)))
    cov = cov.fillna(0).div(pd.Series(expected)) * 100
    print("\n=== % of UTC hours with >=1 observation (2026 = Jan-Aug) ===")
    print(cov.round(1).to_string())
    poor = cov.stack()
    poor = poor[poor < 95]
    print("\n=== Airport-years below 95% hour coverage ===")
    print(poor.round(1).to_string() if len(poor) else "none")

    print("\n=== Missing-value rate per column (% of hourly rows) ===")
    print((h.isna().mean() * 100).round(2).to_string())
    print("(ceiling_ft NaN = no BKN/OVC/VV layer, i.e. unlimited, or sky not reported)")
    print("\n=== Flag rates (% of hours) ===")
    print((h[["thunder", "snow", "freezing", "fog_mist", "rain"]].mean() * 100).round(2).to_string())
    print("\n=== 5 sample rows ===")
    print(h.sample(5, random_state=0).to_string(index=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--airports", nargs="+", default=AIRPORTS)
    args = ap.parse_args(argv)
    airports = [a.upper() for a in args.airports]
    unknown = set(airports) - set(AIRPORTS)
    if unknown:
        ap.error(f"unknown airports: {sorted(unknown)}")
    if not args.build_only:
        print(f"Downloading {len(airports)} airports from IEM -> {RAW_DIR}", flush=True)
        download(airports)
    if not args.download_only:
        print("Building hourly table", flush=True)
        h = build(airports)
        validate(h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
