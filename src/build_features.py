"""Build the modelling table: one row per completed flight, with features known 2 hours before departure.

Prediction time t0 = scheduled departure (UTC) - 2 hours. Every feature below uses only information that
is available at t0:

* schedule   : times, calendar, holidays, distance, how many flights are scheduled at the airports
* history    : late share of the route / airline / airports / flight number over days d-91 .. d-2
               (day d-1 is skipped so that late-evening and overnight flights cannot leak in)
* real time  : what has already happened by t0 - the incoming aircraft's previous flight (only if it
               already departed / arrived / was due by t0), and the mean delay of flights that departed
               the origin, arrived at the destination, or were flown by the airline in [t0-2h, t0)
* weather    : the latest *completed* hourly weather report before t0 at both airports, plus 3-hour summaries

Output: data/features/{train,train_holdout,val,test}.parquet and results/feature_list.json.
Usage:  python src/build_features.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


con = C.duck()
C.FEATURES.mkdir(parents=True, exist_ok=True)
C.RESULTS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------------- 1. base
con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{C.FLIGHTS_GLOB}', union_by_name = true)")
years = [r[0] for r in con.execute("SELECT DISTINCT Year FROM raw ORDER BY 1").fetchall()]
log(f"flight years on disk: {years}")

# Origin airport time zones (needed to turn local schedule times into UTC).
import airportsdata  # noqa: E402

apt = airportsdata.load("IATA")
ostates = con.execute("SELECT Origin, mode(OriginState) FROM raw GROUP BY 1").df()
ostates.columns = ["airport", "state"]
ostates["tz"] = ostates.airport.map(lambda a: apt[a]["tz"] if a in apt else None)
# Airports missing from the time-zone database get the most common time zone of known airports in the same state.
state_tz = ostates.dropna(subset=["tz"]).groupby("state").tz.agg(lambda s: s.mode().iloc[0])
tz_fallback = []
for i in ostates.index[ostates.tz.isna()]:
    a, st = ostates.at[i, "airport"], ostates.at[i, "state"]
    if st not in state_tz:
        raise SystemExit(f"no time zone for airport {a} (state {st})")
    ostates.at[i, "tz"] = state_tz[st]
    tz_fallback.append([a, state_tz[st]])
    log(f"time zone for {a} not in database; using {state_tz[st]} (most common in {st})")
origins = ostates.airport.tolist()
tz_map = ostates[["airport", "tz"]].copy()
con.register("tz_map", tz_map)
log(f"{len(origins)} origin airports, {tz_map.tz.nunique()} time zones")

# Hourly UTC offset for every time zone over the whole period (handles daylight saving time).
hours = pd.date_range("2021-09-01", "2026-10-02", freq="h")
rows = []
for tz in tz_map.tz.unique():
    loc = hours.tz_localize(tz, ambiguous=np.ones(len(hours), dtype=bool), nonexistent="shift_forward")
    utc = loc.tz_convert("UTC").tz_localize(None)
    rows.append(pd.DataFrame({"tz": tz, "local_hour": hours,
                              "offset_min": ((hours - utc) / pd.Timedelta(minutes=1)).astype("int32")}))
con.register("tz_offsets", pd.concat(rows, ignore_index=True))

# Base table. Times: CRSDepTime 'hhmm' local (2400 = midnight at the end of the day).
con.execute("""
CREATE TABLE base AS
WITH f AS (
  SELECT r.*,
         CAST(r.FlightDate AS DATE) + to_minutes(CAST(CAST(substr(CRSDepTime, 1, 2) AS INT) * 60
                                        + CAST(substr(CRSDepTime, 3, 2) AS INT) AS BIGINT)) AS dep_local
  FROM raw r)
SELECT
  row_number() OVER (ORDER BY f.FlightDate, f.Reporting_Airline, f.Flight_Number_Reporting_Airline,
                     f.Origin, f.CRSDepTime) AS fid,
  CAST(f.FlightDate AS DATE) AS FlightDate, f.Year, f.Month, f.DayofMonth, f.DayOfWeek,
  f.Reporting_Airline AS airline, f.Flight_Number_Reporting_Airline AS flight_number,
  f.Tail_Number AS tail, f.Origin AS origin, f.Dest AS dest,
  f.CRSDepTime, f.CRSArrTime, f.dep_local,
  f.dep_local - to_minutes(o.offset_min::BIGINT)                                   AS dep_utc,
  f.Distance AS distance, f.CRSElapsedTime AS crs_elapsed_min,
  f.Cancelled AS cancelled, f.Diverted AS diverted, f.CancellationCode AS cancellation_code,
  f.DepDelay AS dep_delay, f.ArrDelay AS arr_delay, f.ArrDel15 AS label,
  f.CarrierDelay, f.WeatherDelay, f.NASDelay, f.SecurityDelay, f.LateAircraftDelay
FROM f
JOIN tz_map t ON t.airport = f.Origin
LEFT JOIN tz_offsets o ON o.tz = t.tz AND o.local_hour = date_trunc('hour', f.dep_local)
""")
nulls = con.execute("SELECT COUNT(*) FROM base WHERE dep_utc IS NULL").fetchone()[0]
assert nulls == 0, f"{nulls} flights without UTC time"
con.execute("""
CREATE OR REPLACE TABLE base AS
SELECT *,
  dep_utc - INTERVAL 120 MINUTE                                                   AS t0,
  dep_utc + to_minutes(CAST(crs_elapsed_min AS BIGINT))                           AS arr_utc,
  CASE WHEN dep_delay IS NOT NULL THEN dep_utc + to_minutes(CAST(dep_delay AS BIGINT)) END AS dep_act_utc,
  CASE WHEN arr_delay IS NOT NULL
       THEN dep_utc + to_minutes(CAST(crs_elapsed_min + arr_delay AS BIGINT)) END AS arr_act_utc
FROM base
""")
n_base = con.execute("SELECT COUNT(*) FROM base").fetchone()[0]
log(f"base table: {n_base:,} flights")

# --------------------------------------------------------------------------------------------- 2. schedule
import holidays as hol_pkg  # noqa: E402

hdays = sorted(pd.Timestamp(d) for d in hol_pkg.US(years=range(2021, 2028)).keys())
dates = pd.DataFrame({"FlightDate": pd.date_range("2021-09-01", "2026-12-31", freq="D")})
h = np.array(hdays, dtype="datetime64[ns]")
d = dates.FlightDate.values
idx = np.searchsorted(h, d)
nxt = h[np.minimum(idx, len(h) - 1)]
prv = h[np.maximum(idx - 1, 0)]
to_next = ((nxt - d) / np.timedelta64(1, "D")).astype(int)
since = ((d - prv) / np.timedelta64(1, "D")).astype(int)
dates["days_to_holiday"] = np.where(to_next < 0, 30, np.minimum(to_next, 30))
dates["days_since_holiday"] = np.where(since < 0, 30, np.minimum(since, 30))
con.register("hol_df", dates)
con.execute("CREATE TABLE hol AS SELECT CAST(FlightDate AS DATE) AS FlightDate, days_to_holiday, "
            "days_since_holiday FROM hol_df")

con.execute("""
CREATE TABLE f_sched AS
SELECT b.fid,
  CAST(substr(b.CRSDepTime, 1, 2) AS INT) % 24                        AS dep_hour,
  CAST(substr(b.CRSArrTime, 1, 2) AS INT) % 24                        AS arr_hour,
  CAST(substr(b.CRSDepTime, 1, 2) AS INT) * 60 + CAST(substr(b.CRSDepTime, 3, 2) AS INT) AS dep_minute_of_day,
  b.DayOfWeek AS day_of_week, b.Month AS month, dayofyear(b.FlightDate) AS day_of_year,
  h.days_to_holiday, h.days_since_holiday,
  b.distance, b.crs_elapsed_min,
  COUNT(*) OVER (PARTITION BY b.origin, date_trunc('hour', b.dep_utc))  AS origin_sched_deps_hour,
  COUNT(*) OVER (PARTITION BY b.dest,   date_trunc('hour', b.arr_utc))  AS dest_sched_arrs_hour,
  COUNT(*) OVER (PARTITION BY b.origin, b.FlightDate)                   AS origin_sched_deps_day,
  COUNT(*) OVER (PARTITION BY b.airline, b.FlightDate)                  AS airline_sched_flights_day
FROM base b LEFT JOIN hol h USING (FlightDate)
""")
log("schedule features done")

# --------------------------------------------------------------------------------------------- 3. history
# Daily counts per key (all scheduled flights, so every flight's own key-day exists), then a rolling
# window over days d-91 .. d-2. Rates are smoothed towards the network-wide rate of the same window.
M_SMOOTH = 50
con.execute("""
CREATE TABLE day_all AS
SELECT FlightDate, SUM(CASE WHEN label IS NOT NULL THEN 1 ELSE 0 END) AS n, SUM(COALESCE(label, 0)) AS late
FROM base GROUP BY 1
""")
con.execute(f"""
CREATE TABLE prior AS
SELECT FlightDate,
  SUM(late) OVER w / NULLIF(SUM(n) OVER w, 0) AS p90
FROM day_all
WINDOW w AS (ORDER BY FlightDate RANGE BETWEEN INTERVAL 91 DAYS PRECEDING AND INTERVAL 2 DAYS PRECEDING)
""")

history_keys = {
    "route": "origin || '-' || dest",
    "airline": "airline",
    "origin": "origin",
    "dest": "dest",
    "airline_origin": "airline || '-' || origin",
    "flightno": "airline || '-' || CAST(flight_number AS VARCHAR) || '-' || origin",
}
hist_cols = []
con.execute("CREATE TABLE f_hist AS SELECT fid, FlightDate FROM base")
for name, expr in history_keys.items():
    con.execute(f"""
    CREATE OR REPLACE TABLE hk AS
    WITH daily AS (
      SELECT {expr} AS k, FlightDate,
             SUM(CASE WHEN label IS NOT NULL THEN 1 ELSE 0 END) AS n, SUM(COALESCE(label, 0)) AS late
      FROM base GROUP BY 1, 2),
    rolled AS (
      SELECT k, FlightDate,
        SUM(n)    OVER w90 AS n90, SUM(late) OVER w90 AS late90,
        SUM(n)    OVER w7  AS n7,  SUM(late) OVER w7  AS late7
      FROM daily
      WINDOW w90 AS (PARTITION BY k ORDER BY FlightDate
                     RANGE BETWEEN INTERVAL 91 DAYS PRECEDING AND INTERVAL 2 DAYS PRECEDING),
             w7  AS (PARTITION BY k ORDER BY FlightDate
                     RANGE BETWEEN INTERVAL 8 DAYS PRECEDING AND INTERVAL 2 DAYS PRECEDING))
    SELECT r.k, r.FlightDate,
      (COALESCE(r.late90, 0) + {M_SMOOTH} * p.p90) / (COALESCE(r.n90, 0) + {M_SMOOTH}) AS rate90,
      COALESCE(r.n90, 0) AS n90,
      CASE WHEN r.n7 > 0 THEN (r.late7 + 10 * p.p90) / (r.n7 + 10) END AS rate7
    FROM rolled r JOIN prior p USING (FlightDate)
    """)
    cols = [f"hist_{name}_rate90", f"hist_{name}_n90"] + ([f"hist_{name}_rate7"] if name in ("origin", "airline", "route") else [])
    sel = [f"hk.rate90 AS hist_{name}_rate90", f"hk.n90 AS hist_{name}_n90"]
    if name in ("origin", "airline", "route"):
        sel.append(f"hk.rate7 AS hist_{name}_rate7")
    con.execute(f"""
    CREATE OR REPLACE TABLE f_hist AS
    WITH keyed AS (SELECT fid, {expr} AS k FROM base)
    SELECT h.*, {', '.join(sel)}
    FROM f_hist h JOIN keyed USING (fid)
    LEFT JOIN hk ON hk.k = keyed.k AND hk.FlightDate = h.FlightDate
    """)
    hist_cols += cols
    log(f"history feature '{name}' done")
con.execute("CREATE OR REPLACE TABLE f_hist AS SELECT h.*, p.p90 AS hist_network_rate90 FROM f_hist h JOIN prior p USING (FlightDate)")
hist_cols.append("hist_network_rate90")

# --------------------------------------------------------------------------------------------- 4. aircraft
# Previous flight of the same aircraft (tail number), if it ended at this flight's origin within 18 hours.
# Status at t0:   0 = not yet due   1 = departed (delay known)   2 = due but not departed (delay >= t0 - sched)
#                 3 = cancelled (known once its scheduled departure has passed)
con.execute("""
CREATE TABLE f_aircraft AS
WITH seq AS (
  SELECT fid, tail, origin, dest, dep_utc, arr_utc, t0, FlightDate,
    LAG(dest)        OVER w AS p_dest,     LAG(dep_utc)     OVER w AS p_dep_utc,
    LAG(arr_utc)     OVER w AS p_arr_utc,  LAG(dep_act_utc) OVER w AS p_dep_act_utc,
    LAG(arr_act_utc) OVER w AS p_arr_act_utc,
    LAG(dep_delay)   OVER w AS p_dep_delay, LAG(arr_delay)  OVER w AS p_arr_delay,
    LAG(cancelled)   OVER w AS p_cancelled,
    row_number() OVER (PARTITION BY tail, FlightDate ORDER BY dep_utc) AS leg_of_day
  FROM base
  WHERE tail IS NOT NULL AND tail NOT IN ('', 'N/A')
  WINDOW w AS (PARTITION BY tail ORDER BY dep_utc, fid)),
valid AS (
  SELECT *, COALESCE(p_dest = origin AND p_dep_utc >= dep_utc - INTERVAL 18 HOUR, FALSE) AS has_prev FROM seq)
SELECT fid, leg_of_day,
  CASE WHEN has_prev THEN date_diff('minute', p_arr_utc, dep_utc) END AS turnaround_sched_min,
  CASE WHEN NOT has_prev THEN NULL
       WHEN p_cancelled = 1 AND p_dep_utc <= t0 THEN 3
       WHEN p_dep_act_utc IS NOT NULL AND p_dep_act_utc <= t0 THEN 1
       WHEN p_dep_utc <= t0 THEN 2
       ELSE 0 END AS prev_status,
  CASE WHEN NOT has_prev THEN NULL
       WHEN p_cancelled = 1 AND p_dep_utc <= t0 THEN NULL
       WHEN p_dep_act_utc IS NOT NULL AND p_dep_act_utc <= t0 THEN p_dep_delay
       WHEN p_dep_utc <= t0 THEN date_diff('minute', p_dep_utc, t0)
       END AS prev_dep_delay_known,
  CASE WHEN has_prev AND p_arr_act_utc IS NOT NULL AND p_arr_act_utc <= t0 THEN p_arr_delay END
       AS prev_arr_delay_known
FROM valid
""")
log("aircraft (previous leg) features done")

# --------------------------------------------------------------------------------------------- 5. real time
# Mean delay of events in [t0 - 2h, t0) via cumulative sums and two ASOF joins (event time strictly < t).
def recent(name: str, key: str, ts: str, val: str, where: str, flight_key: str) -> None:
    con.execute(f"""
    CREATE OR REPLACE TABLE ev AS
    SELECT {key} AS k, {ts} AS ts,
      SUM({val}) OVER (PARTITION BY {key} ORDER BY {ts} RANGE UNBOUNDED PRECEDING) AS cs,
      COUNT(*)   OVER (PARTITION BY {key} ORDER BY {ts} RANGE UNBOUNDED PRECEDING) AS cc
    FROM base WHERE {where}
    """)
    con.execute(f"""
    CREATE OR REPLACE TABLE rt_{name} AS
    WITH q AS (SELECT fid, {flight_key} AS k, t0, t0 - INTERVAL 120 MINUTE AS t_lo FROM base),
    a AS (SELECT q.fid, q.k, q.t_lo, e.cs AS cs1, e.cc AS cc1
          FROM q ASOF LEFT JOIN ev e ON q.k = e.k AND q.t0 > e.ts),
    b AS (SELECT a.*, e.cs AS cs0, e.cc AS cc0
          FROM a ASOF LEFT JOIN ev e ON a.k = e.k AND a.t_lo > e.ts)
    SELECT fid,
      COALESCE(cc1, 0) - COALESCE(cc0, 0) AS {name}_n,
      CASE WHEN COALESCE(cc1, 0) - COALESCE(cc0, 0) > 0
           THEN (COALESCE(cs1, 0) - COALESCE(cs0, 0)) / (COALESCE(cc1, 0) - COALESCE(cc0, 0)) END AS {name}_mean
    FROM b
    """)
    log(f"real-time feature '{name}' done")


recent("rt_origin_dep_delay", "origin", "dep_act_utc", "dep_delay", "dep_act_utc IS NOT NULL", "origin")
recent("rt_dest_arr_delay", "dest", "arr_act_utc", "arr_delay", "arr_act_utc IS NOT NULL", "dest")
recent("rt_airline_dep_delay", "airline", "dep_act_utc", "dep_delay", "dep_act_utc IS NOT NULL", "airline")
recent("rt_network_dep_delay", "'all'", "dep_act_utc", "dep_delay", "dep_act_utc IS NOT NULL", "'all'")
# Cancellations become known by their scheduled departure time.
recent("rt_origin_cancel", "origin", "dep_utc", "cancelled", "TRUE", "origin")
recent("rt_airline_cancel", "airline", "dep_utc", "cancelled", "TRUE", "airline")

# --------------------------------------------------------------------------------------------- 6. weather
wx = pd.read_parquet(C.WEATHER)
wx = wx.sort_values(["airport", "hour_utc"]).reset_index(drop=True)
for c in ["thunder", "snow", "freezing", "fog_mist", "rain"]:
    wx[c] = wx[c].astype("float32")
roll = (wx.set_index("hour_utc").groupby("airport")
          .rolling("3h")
          .agg({"precip_in": "sum", "visibility_mi": "min", "wind_kt": "max", "gust_kt": "max",
                "thunder": "max", "snow": "max", "freezing": "max"})
          .rename(columns=lambda c: f"{c}_3h").reset_index())
wx = wx.merge(roll, on=["airport", "hour_utc"], how="left")
wx["ceiling_ft"] = wx["ceiling_ft"].fillna(30000)          # no ceiling reported = unlimited
wx["gust_kt"] = wx["gust_kt"].fillna(0)
wx["gust_kt_3h"] = wx["gust_kt_3h"].fillna(0)
con.register("wx", wx)
con.execute("CREATE TABLE wxt AS SELECT * FROM wx")
wx_vars = ["temp_f", "dewpoint_f", "wind_kt", "gust_kt", "visibility_mi", "precip_in", "ceiling_ft",
           "thunder", "snow", "freezing", "fog_mist", "rain",
           "precip_in_3h", "visibility_mi_3h", "wind_kt_3h", "gust_kt_3h", "thunder_3h", "snow_3h", "freezing_3h"]

wx_cols = []
for side in ("origin", "dest"):
    sel = ", ".join(f"CASE WHEN ok THEN w.{v} END AS wx_{side}_{v}" for v in wx_vars)
    con.execute(f"""
    CREATE OR REPLACE TABLE wx_{side} AS
    WITH q AS (SELECT fid, {side} AS airport, date_trunc('hour', t0) - INTERVAL 1 HOUR AS target FROM base),
    j AS (SELECT q.fid, q.target, w.*
          FROM q ASOF LEFT JOIN wxt w ON q.airport = w.airport AND q.target >= w.hour_utc)
    SELECT fid, {sel}, CASE WHEN ok THEN 1 ELSE 0 END AS wx_{side}_available,
           CASE WHEN ok THEN w.hour_utc END AS wx_{side}_hour_used
    FROM (SELECT *, (hour_utc IS NOT NULL AND target - hour_utc <= INTERVAL 3 HOUR) AS ok FROM j) w
    """)
    wx_cols += [f"wx_{side}_{v}" for v in wx_vars] + [f"wx_{side}_available"]
    log(f"weather features for {side} done")
del wx, roll

# --------------------------------------------------------------------------------------------- 7. leakage checks
chk = con.execute("""
SELECT
  SUM(CASE WHEN a.prev_status = 1 AND a.prev_dep_delay_known IS NULL THEN 1 ELSE 0 END) AS bad_status,
  MAX(CASE WHEN a.prev_status = 2 THEN a.prev_dep_delay_known END) AS max_lower_bound
FROM f_aircraft a
""").fetchone()
log(f"aircraft sanity: status-1 rows without delay = {chk[0]}, largest 'due but not departed' bound = {chk[1]} min")
assert chk[0] == 0
# every weather report used must cover an hour that ended at or before t0
bad_wx_by_side = {}
for side in ("origin", "dest"):
    bad_wx = con.execute(f"""
    SELECT COUNT(*) FROM base b JOIN wx_{side} w USING (fid)
    WHERE w.wx_{side}_hour_used + INTERVAL 1 HOUR > b.t0""").fetchone()[0]
    log(f"weather sanity ({side}): reports ending after t0 = {bad_wx}")
    assert bad_wx == 0
    bad_wx_by_side[side] = bad_wx
# real-time windows must end strictly before t0 (checked on a sample by recomputing directly)
smp = con.execute("""
WITH s AS (SELECT fid, origin, t0 FROM base USING SAMPLE 2000 ROWS (reservoir, 7))
SELECT s.fid, r.rt_origin_dep_delay_n AS n_feat,
  (SELECT COUNT(*) FROM base e WHERE e.origin = s.origin AND e.dep_act_utc >= s.t0 - INTERVAL 120 MINUTE
                                AND e.dep_act_utc < s.t0) AS n_direct
FROM s JOIN rt_rt_origin_dep_delay r USING (fid)""").df()
mism = int((smp.n_feat != smp.n_direct).sum())
log(f"real-time sanity: {mism} of {len(smp)} sampled flights differ from a direct recount")
assert mism == 0
C.RESULTS.mkdir(parents=True, exist_ok=True)
(C.RESULTS / "leakage_checks.json").write_text(json.dumps({
    "previous_flight_status_departed_without_known_delay": int(chk[0]),
    "weather_reports_ending_after_t0_origin": int(bad_wx_by_side["origin"]),
    "weather_reports_ending_after_t0_dest": int(bad_wx_by_side["dest"]),
    "realtime_recount_mismatches": mism,
    "realtime_recount_sample": len(smp),
    "airports_with_time_zone_fallback": tz_fallback,
}, indent=2))

# --------------------------------------------------------------------------------------------- 8. assemble
rt_cols = [f"{n}_{s}" for n in ("rt_origin_dep_delay", "rt_dest_arr_delay", "rt_airline_dep_delay",
                                "rt_network_dep_delay", "rt_origin_cancel", "rt_airline_cancel")
           for s in ("n", "mean")]
rt_cols.remove("rt_network_dep_delay_n")
sched_cols = ["dep_hour", "arr_hour", "dep_minute_of_day", "day_of_week", "month", "day_of_year",
              "days_to_holiday", "days_since_holiday", "distance", "crs_elapsed_min",
              "origin_sched_deps_hour", "dest_sched_arrs_hour", "origin_sched_deps_day", "airline_sched_flights_day"]
air_cols = ["leg_of_day", "turnaround_sched_min", "prev_status", "prev_dep_delay_known", "prev_arr_delay_known"]
cat_cols = ["airline", "origin", "dest"]
feature_groups = {"schedule": cat_cols + sched_cols, "history": hist_cols, "aircraft": air_cols,
                  "realtime": rt_cols, "weather": wx_cols}

rng = np.random.default_rng(C.SEED)
train_days = pd.date_range(f"{C.TRAIN_YEARS[0]}-01-01", f"{C.TRAIN_YEARS[-1]}-12-31", freq="D")
holdout = pd.DataFrame({"FlightDate": train_days[rng.random(len(train_days)) < C.HOLDOUT_DAY_SHARE]})
con.register("holdout_days", holdout)

rt_joins = "\n".join(f"LEFT JOIN rt_{n} USING (fid)" for n in ("rt_origin_dep_delay", "rt_dest_arr_delay",
                     "rt_airline_dep_delay", "rt_network_dep_delay", "rt_origin_cancel", "rt_airline_cancel"))
keep_info = ["fid", "FlightDate", "Year", "tail", "flight_number", "dep_utc", "t0", "dep_delay", "arr_delay",
             "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
con.execute(f"""
CREATE TABLE final AS
SELECT
  CASE WHEN b.Year BETWEEN {C.TRAIN_YEARS[0]} AND {C.TRAIN_YEARS[-1]}
            AND b.FlightDate IN (SELECT FlightDate FROM holdout_days) THEN 'train_holdout'
       WHEN b.Year BETWEEN {C.TRAIN_YEARS[0]} AND {C.TRAIN_YEARS[-1]} THEN 'train'
       WHEN b.Year = {C.VAL_YEAR} THEN 'val'
       WHEN b.Year = {C.TEST_YEAR} THEN 'test' END AS split,
  {', '.join('b.' + c for c in keep_info)},
  b.airline, b.origin, b.dest,
  CAST(b.label AS TINYINT) AS label,
  {', '.join('s.' + c for c in sched_cols)}, {', '.join('h.' + c for c in hist_cols)},
  {', '.join(air_cols)}, {', '.join(rt_cols)}, {', '.join(wx_cols)}
FROM base b
JOIN f_sched s USING (fid)
JOIN f_hist h USING (fid)
LEFT JOIN f_aircraft USING (fid)
{rt_joins}
LEFT JOIN wx_origin USING (fid)
LEFT JOIN wx_dest USING (fid)
WHERE b.label IS NOT NULL AND b.Year >= {C.FIRST_YEAR}
""")
counts = con.execute("SELECT split, COUNT(*), AVG(label) FROM final GROUP BY 1 ORDER BY 1").fetchall()
for s, n, p in counts:
    log(f"split {s:14s} {n:>11,} rows, late share {p:.4f}")

for s, _, _ in counts:
    out = C.FEATURES / f"{s}.parquet"
    con.execute(f"COPY (SELECT * FROM final WHERE split = '{s}') TO '{out.as_posix()}' "
                f"(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)")
    log(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")

# Missing-value profile per feature (on the training split)
all_feats = [c for g in feature_groups.values() for c in g]
miss = con.execute("SELECT " + ", ".join(f"AVG(CASE WHEN {c} IS NULL THEN 1.0 ELSE 0 END) AS \"{c}\"" for c in all_feats)
                   + " FROM final WHERE split = 'train'").df().T[0]
meta = {"feature_groups": feature_groups, "categorical": cat_cols, "label": "label",
        "info_columns": keep_info, "prediction_lead_min": C.PREDICTION_LEAD_MIN,
        "history_window_days": [-91, -2], "history_smoothing_m": M_SMOOTH,
        "rows": {s: n for s, n, _ in counts}, "late_share": {s: p for s, _, p in counts},
        "train_missing_share": {k: round(float(v), 4) for k, v in miss.items()},
        "holdout_days": len(holdout)}
(C.RESULTS / "feature_list.json").write_text(json.dumps(meta, indent=2, default=str))
(C.RESULTS / "models" / "category_levels.json").unlink(missing_ok=True)   # cached levels must be recomputed from new features
log(f"done: {len(all_feats)} features in {len(feature_groups)} groups")
