"""Outlier detection: which airport-days look nothing like that airport's usual days?

Idea. A normal airport-day looks like the same airport's other days in the same calendar month. An outlier
is a day of disruption (storm, IT outage, airline meltdown) on which far more flights than usual are late or
cancelled. "Normal" is defined per airport, because a busy hub has more delays on an ordinary day than a
small airport.

Steps
1. Airport-day table (departure airport = Origin, local FlightDate, Year >= 2022): n_sched, late_share,
   cancel_rate, mean_arr_delay. Keep airport-days with n_sched >= 30. Late share and mean delay are left
   missing when fewer than 10 flights completed (the cancellation z then decides the score).
2. Baseline per (airport, calendar month) over all years: median and MAD (x 1.4826).
   Robust z = (x - median) / max(MAD_scaled, floor). Floors: 0.02 for both shares, 3 minutes for mean delay.
3. Outlier score = max of the three z-scores; "driver" = the feature giving the max. Flag the top 1%.
4. Isolation Forest on the 3-d robust-z profile as a cross-check (overlap, Jaccard, Spearman).
   Sensitivity (added after a design review, not tuned on events): "balanced" score = max of the three z's,
   each divided by its own 99th percentile, so the cancellation z no longer dominates. Steps 1-3 stay primary.
5. Evaluation against pre-registered known events (src/known_events.csv), corrected for chance:
   binomial p-value under the 1% base rate and a matched control (same airports, same dates, other years).
6. Precision by inspection: annotated top 30 (airline, weather, network context, explanation category).
7. Pair inspection: top 5 outliers vs that airport's typical day in the same month.
8. Figures (results/figures/outlier_*.png).

Outputs: results/outliers/*.csv, results/outliers/summary.json, data/outliers/airport_days_scored.parquet.
Usage:  python src/outliers.py
"""
from __future__ import annotations

import glob
import json
import os
import re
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


# ----------------------------------------------------------------------------------------------- settings
MIN_SCHED = 30                  # airport-days with fewer scheduled departures are too noisy
MIN_COMPLETED = 10              # late share / mean delay need >= 10 completed flights, else missing (the day
                                # is then scored on its cancellation rate alone; avoids 1-flight averages)
MIN_BASELINE_DAYS = 20          # an (airport, month) baseline needs at least this many days
TOP_SHARE = 0.01                # flag the top 1% of airport-days
MAD_SCALE = 1.4826              # MAD -> standard deviation for normal data
FEATURES = ["late_share", "cancel_rate", "mean_arr_delay"]
FLOORS = {"late_share": 0.02, "cancel_rate": 0.02, "mean_arr_delay": 3.0}   # min scale for the robust z
N_NATIONWIDE = 30               # NATIONWIDE events = the 30 busiest departure airports
N_TOP_ANNOTATE, N_PAIRS = 30, 5
# Explanation rules for the annotated top list
WX_MIN_HOURS = 2                # >= 2 hours with thunder or snow or freezing precipitation
WX_MIN_VIS = 1.0                # or minimum visibility below 1 mile
WX_MIN_GUST = 40.0              # or a gust of 40 kt or more
AIRLINE_SHARE = 0.60            # >= 60% of the day's cancellations from one airline ...
AIRLINE_MIN_CANCEL = 10         # ... and at least 10 cancellations (so 2 of 3 does not count)
NETWORK_MIN_AIRPORTS = 10       # >= 10 airports flagged on the same date

OUT = C.RESULTS / "outliers"
FIG = C.FIGURES
BIG = C.DATA / "outliers"
for d in (OUT, FIG, BIG):
    d.mkdir(parents=True, exist_ok=True)

# Colours (light-mode reference palette): blue = main series, orange = flagged, grey = context.
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5,
})

con = C.duck()

# ------------------------------------------------------------------------------- 1. airport-day table
# Only 2022+ files (another job may be writing 2021 files into the same folder), and Year >= 2022 in SQL.
files = []
for f in sorted(glob.glob(C.FLIGHTS_GLOB)):
    m = re.search(r"(\d{4})_\d{2}\.parquet$", f)
    if m is None or int(m.group(1)) >= C.FIRST_YEAR:
        files.append(f)
if not files:
    raise SystemExit(f"no flight files match {C.FLIGHTS_GLOB}")
con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet({files!r}, union_by_name = true) "
            f"WHERE Year >= {C.FIRST_YEAR}")
log(f"{len(files)} flight files ({Path(files[0]).name} .. {Path(files[-1]).name})")

con.execute("""
CREATE TABLE fl AS
SELECT Origin AS airport, CAST(FlightDate AS DATE) AS date, Reporting_Airline AS airline,
       CAST(Cancelled AS INT) AS cancelled,
       (Cancelled = 0 AND Diverted = 0) AS completed,
       CAST(ArrDel15 AS DOUBLE) AS arr_del15, CAST(ArrDelay AS DOUBLE) AS arr_delay
FROM raw
""")
days = con.execute("""
SELECT airport, date,
       COUNT(*)                                        AS n_sched,
       SUM(CASE WHEN completed THEN 1 ELSE 0 END)      AS n_completed,
       SUM(cancelled)                                  AS n_cancel,
       AVG(CASE WHEN completed THEN arr_del15 END)     AS late_share,
       AVG(cancelled)                                  AS cancel_rate,
       AVG(CASE WHEN completed THEN arr_delay END)     AS mean_arr_delay
FROM fl GROUP BY ALL
""").df()
days["date"] = pd.to_datetime(days["date"])
# DuckDB's parallel GROUP BY returns rows in arbitrary order; fix it so ties and Isolation Forest are reproducible.
days = days.sort_values(["airport", "date"]).reset_index(drop=True)
n_all = len(days)
total_dep = days.groupby("airport")["n_sched"].sum().sort_values(ascending=False)
days = days[days["n_sched"] >= MIN_SCHED].copy()
few = days["n_completed"] < MIN_COMPLETED
days.loc[few, ["late_share", "mean_arr_delay"]] = np.nan
log(f"{int(few.sum())} airport-days with < {MIN_COMPLETED} completed flights: late share / mean delay set missing")
log(f"airport-days: {n_all:,} total, {len(days):,} with n_sched >= {MIN_SCHED} "
    f"({days.airport.nunique()} airports, {days.date.min().date()} .. {days.date.max().date()})")

# ------------------------------------------------------------------- 2. robust z vs airport-month baseline
days["month"] = days["date"].dt.month
g = days.groupby(["airport", "month"])
base = g.size().rename("baseline_days").to_frame()
for f in FEATURES + ["n_sched"]:
    med = g[f].median().rename(f"{f}_med")
    base = base.join(med)
for f in FEATURES:
    dev = (days[f] - days.groupby(["airport", "month"])[f].transform("median")).abs()
    base = base.join(dev.groupby([days["airport"], days["month"]]).median().rename(f"{f}_mad")
                     * MAD_SCALE)
base = base.reset_index()
days = days.merge(base, on=["airport", "month"], how="left")
n_before = len(days)
days = days[days["baseline_days"] >= MIN_BASELINE_DAYS].copy()
log(f"dropped {n_before - len(days):,} airport-days whose airport-month baseline has < "
    f"{MIN_BASELINE_DAYS} days; {len(days):,} remain")

for f in FEATURES:
    scale = np.maximum(days[f"{f}_mad"].fillna(0), FLOORS[f])
    days[f"z_{f}"] = (days[f] - days[f"{f}_med"]) / scale
    log(f"  {f}: floor {FLOORS[f]} used on {(days[f'{f}_mad'] < FLOORS[f]).mean():.1%} of airport-days")
ZCOLS = [f"z_{f}" for f in FEATURES]
n_nan = int(days[ZCOLS].isna().any(axis=1).sum())   # days with < MIN_COMPLETED completed flights: no late/delay z
days["score"] = days[ZCOLS].max(axis=1, skipna=True)
days["driver"] = days[ZCOLS].fillna(-np.inf).idxmax(axis=1).str.removeprefix("z_")

# ---------------------------------------------------------------------------------- 3. flag the top 1%
N = len(days)
n_flag = int(np.ceil(TOP_SHARE * N))
# Ties (e.g. many fully cancelled days share the same capped z) are broken by the number of cancellations.
days = days.sort_values(["score", "n_cancel", "n_sched"], ascending=False, kind="stable").reset_index(drop=True)
days["rank"] = np.arange(1, N + 1)
days["top_pct"] = 100 * days["rank"] / N           # 0.01 = the very top, 100 = the most ordinary day
days["flagged"] = days["rank"] <= n_flag
threshold = float(days.loc[n_flag - 1, "score"])
log(f"N = {N:,} airport-days, top 1% = {n_flag:,}, score threshold = {threshold:.2f}; "
    f"{n_nan} days with missing late/delay z (score uses the cancellation z)")
log("driver of flagged days: " + days.loc[days.flagged, "driver"].value_counts().to_string().replace("\n", ", "))

# --------------------------------------------------------------------------------- 4. Isolation Forest
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402

Z = days[ZCOLS].fillna(0.0).to_numpy()   # missing late/delay z (too few completed flights) -> 0 (= typical)
iso = IsolationForest(n_estimators=300, random_state=C.SEED, n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
iso.fit(Z)
days["iforest_score"] = -iso.score_samples(Z)      # higher = more anomalous
iso_rank = days["iforest_score"].rank(ascending=False, method="first")
days["iforest_flagged"] = iso_rank <= n_flag
a, b = set(days.index[days.flagged]), set(days.index[days.iforest_flagged])
overlap = len(a & b)
jaccard = overlap / len(a | b)
rho = float(spearmanr(days["score"], days["iforest_score"]).statistic)
# Isolation Forest also isolates unusually *good* days (very negative z); count those in its top 1%.
iso_low = int((days.loc[days.iforest_flagged, ZCOLS].max(axis=1) < 0).sum())
log(f"Isolation Forest: overlap {overlap}/{n_flag} ({overlap / n_flag:.1%}), Jaccard {jaccard:.3f}, "
    f"Spearman {rho:.3f}; IF-flagged days with all z < 0: {iso_low}")

# ------------------------------------------------------------ 4b. sensitivity: "balanced" variant (post-hoc)
# The primary score above is the pre-specified method. Because the 0.02 cancellation floor binds on most
# airport-days, the primary score is in practice a cancellation detector. As a sensitivity check (added after a
# design review, not tuned on the events) each feature's robust z is divided by its own 99th percentile over all
# airport-days, so the 1% tail of every feature maps to 1.0; score_bal = max of the three rescaled z's.
P99 = {z: float(days[z].quantile(0.99)) for z in ZCOLS}
BCOLS = [f"b_{f}" for f in FEATURES]
for f in FEATURES:
    days[f"b_{f}"] = days[f"z_{f}"] / P99[f"z_{f}"]
days["score_bal"] = days[BCOLS].max(axis=1, skipna=True)
days["driver_bal"] = days[BCOLS].fillna(-np.inf).idxmax(axis=1).str.removeprefix("b_")
order = days.sort_values(["score_bal", "n_cancel", "n_sched"], ascending=False, kind="stable").index
days.loc[order, "rank_bal"] = np.arange(1, N + 1)
days["rank_bal"] = days["rank_bal"].astype(int)
days["top_pct_bal"] = 100 * days["rank_bal"] / N
days["flagged_bal"] = days["rank_bal"] <= n_flag
threshold_bal = float(days.loc[days.rank_bal == n_flag, "score_bal"].iloc[0])
ov_bal = int((days.flagged & days.flagged_bal).sum())
jac_bal = ov_bal / int((days.flagged | days.flagged_bal).sum())
rho_bal = float(spearmanr(days["score"], days["score_bal"]).statistic)
drv_bal = {k: int(v) for k, v in days.loc[days.flagged_bal, "driver_bal"].value_counts().items()}
log(f"balanced variant: p99 of z = { {k: round(v, 2) for k, v in P99.items()} }, threshold {threshold_bal:.3f}, "
    f"drivers {drv_bal}, overlap with primary {ov_bal}/{n_flag} (Jaccard {jac_bal:.3f}, Spearman {rho_bal:.3f})")

# ----------------------------------------------------------------------------- 5. known-event evaluation
# Expand each event to airport-days; NATIONWIDE = the 30 busiest departure airports. Matched controls: the same
# airports on the same calendar dates (month-day range) in the other years 2022-2026 that have data.
from scipy.stats import binom  # noqa: E402

events = pd.read_csv(Path(__file__).resolve().parent / "known_events.csv")
busiest = [a for a in total_dep.index[:N_NATIONWIDE]]
YEARS = range(C.FIRST_YEAR, days.date.max().year + 1)
rows, crows = [], []
for i, e in events.iterrows():
    apts = busiest if e["airports"].strip().upper() == "NATIONWIDE" else e["airports"].split()
    st, en = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
    for d in pd.date_range(st, en, freq="D"):
        for ap in apts:
            rows.append({"event_id": i, "event": e["event"], "airport": ap, "date": d})
    for y in YEARS:
        if y == st.year:
            continue
        off = pd.DateOffset(years=y - st.year)
        for d in pd.date_range(st + off, en + off, freq="D"):
            for ap in apts:
                crows.append({"event_id": i, "airport": ap, "date": d})
ev_keys, ctrl_keys = pd.DataFrame(rows), pd.DataFrame(crows)
VARIANTS = {"": ("flagged", "rank", "top_pct", "score"), "bal_": ("flagged_bal", "rank_bal", "top_pct_bal", "score_bal")}


def event_table(prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc, rc, pc, sc = VARIANTS[prefix]
    cols = ["airport", "date", fc, rc, pc, sc]
    ev = ev_keys.merge(days[cols], on=["airport", "date"], how="left")
    ev["available"] = ev[sc].notna()
    ct = ctrl_keys.merge(days[cols], on=["airport", "date"], how="inner")   # inner = control days with data
    out = []
    for i, e in events.iterrows():
        av = ev[(ev.event_id == i) & ev.available]
        cv = ct[ct.event_id == i]
        n, k = len(av), int(av[fc].sum())
        best = av.loc[av[rc].idxmin()] if n else None
        share = k / n if n else np.nan
        cshare = float(cv[fc].mean()) if len(cv) else np.nan
        p = float(binom.sf(k - 1, n, TOP_SHARE)) if n else np.nan
        out.append({
            f"{prefix}n_in_top1pct": k, f"{prefix}share_in_top1pct": round(share, 4),
            f"{prefix}binom_p": p,
            f"{prefix}ctrl_n_available": len(cv), f"{prefix}ctrl_n_in_top1pct": int(cv[fc].sum()),
            f"{prefix}ctrl_share": round(cshare, 4),
            f"{prefix}best_top_pct": round(float(best[pc]), 3) if best is not None else np.nan,
            f"{prefix}best_airport_day": f"{best['airport']} {best['date'].date()}" if best is not None else "",
            f"{prefix}best_score": round(float(best[sc]), 3) if best is not None else np.nan,
            f"{prefix}any_hit": k > 0,
            # primary criterion: unlikely under the 1% base rate AND above the same airports/dates in other years
            f"{prefix}detected_beyond_chance": bool(n and p < 0.01 and (len(cv) == 0 or share > cshare)),
        })
    return pd.DataFrame(out), ev


base_cols = []
for i, e in events.iterrows():
    n = int(ev_keys[ev_keys.event_id == i].merge(days[["airport", "date"]], on=["airport", "date"]).shape[0])
    base_cols.append({
        "event": e["event"], "start": e["start"], "end": e["end"], "type": e["type"],
        "airports": "NATIONWIDE (top 30)" if e["airports"].strip().upper() == "NATIONWIDE" else e["airports"],
        "airport_days_listed": int((ev_keys.event_id == i).sum()), "n_available": n,
        "expected_hits_random": round(n * TOP_SHARE, 2), "p_any_hit_random": round(1 - (1 - TOP_SHARE) ** n, 4)})
ev_prim, ev_days = event_table("")
ev_bal, ev_days_bal = event_table("bal_")
event_eval = pd.concat([pd.DataFrame(base_cols), ev_prim, ev_bal], axis=1)
event_eval.to_csv(OUT / "event_eval.csv", index=False)


def recall_of(ev: pd.DataFrame, fc: str, drop_ids=()) -> tuple[float, int]:
    u = ev[ev.available & ~ev.event_id.isin(drop_ids)].drop_duplicates(["airport", "date"])
    return float(u[fc].mean()), len(u)


shutdown = events.index[events["type"].str.contains("government", case=False)]
recall, n_uniq = recall_of(ev_days, "flagged")
recall_ns, n_uniq_ns = recall_of(ev_days, "flagged", shutdown)
recall_bal, _ = recall_of(ev_days_bal, "flagged_bal")
recall_bal_ns, _ = recall_of(ev_days_bal, "flagged_bal", shutdown)
log(f"event recall: primary {recall:.3f} on {n_uniq} airport-days (lift {recall / TOP_SHARE:.1f}x), "
    f"excl. shutdown {recall_ns:.3f} on {n_uniq_ns}; balanced {recall_bal:.3f} (lift {recall_bal / TOP_SHARE:.1f}x), "
    f"excl. shutdown {recall_bal_ns:.3f}")
with pd.option_context("display.width", 250):
    print(event_eval[["event", "n_available", "p_any_hit_random", "n_in_top1pct", "binom_p", "ctrl_share",
                      "any_hit", "detected_beyond_chance", "bal_n_in_top1pct", "bal_binom_p", "bal_ctrl_share",
                      "bal_detected_beyond_chance"]].to_string(index=False), flush=True)

# ------------------------------------------------------------------------- 6. annotate flagged days
flag = days[days.flagged].copy()
flag["n_other_flagged_same_day"] = flag.groupby("date")["airport"].transform("size") - 1

# Airline with the most cancellations at that airport that day.
con.register("flag_keys", flag[["airport", "date"]])
air = con.execute("""
WITH c AS (
  SELECT f.airport, f.date, f.airline, SUM(f.cancelled) AS n_c
  FROM fl f JOIN flag_keys k ON f.airport = k.airport AND f.date = CAST(k.date AS DATE)
  GROUP BY ALL),
r AS (SELECT *, n_c / SUM(n_c) OVER (PARTITION BY airport, date) AS share,
             row_number() OVER (PARTITION BY airport, date ORDER BY n_c DESC, airline) AS rk FROM c)
SELECT airport, date, airline AS top_cancel_airline, CAST(n_c AS INT) AS top_airline_cancels,
       share AS top_airline_cancel_share
FROM r WHERE rk = 1
""").df()
air["date"] = pd.to_datetime(air["date"])
flag = flag.merge(air, on=["airport", "date"], how="left")
no_c = flag["n_cancel"] == 0
flag.loc[no_c, "top_cancel_airline"] = None
flag.loc[no_c, "top_airline_cancel_share"] = np.nan

# Weather on the local calendar day (UTC hours converted with each airport's time zone).
import airportsdata  # noqa: E402

apt_db = airportsdata.load("IATA")
wx = pd.read_parquet(C.WEATHER)
wx = wx[wx.airport.isin(flag.airport.unique())]
parts = []
for ap, w in wx.groupby("airport"):
    w = w.copy()
    loc = pd.to_datetime(w["hour_utc"]).dt.tz_localize("UTC").dt.tz_convert(apt_db[ap]["tz"])
    w["date"] = loc.dt.tz_localize(None).dt.normalize()
    parts.append(w)
wx_day = (pd.concat(parts).assign(wx_hours=1)
          .groupby(["airport", "date"])
          .agg(wx_hours=("wx_hours", "sum"), thunder_h=("thunder", "sum"), snow_h=("snow", "sum"),
               freezing_h=("freezing", "sum"), min_vis_mi=("visibility_mi", "min"),
               max_gust_kt=("gust_kt", "max"), precip_in=("precip_in", "sum"))
          .reset_index()) if parts else pd.DataFrame(columns=["airport", "date"])
flag = flag.merge(wx_day, on=["airport", "date"], how="left")
flag["weather_covered"] = flag["wx_hours"].notna()

# Known event match (same expansion as the evaluation).
match = (ev_days.groupby(["airport", "date"])["event"].agg(lambda s: "; ".join(sorted(set(s))))
         .rename("known_event").reset_index())
flag = flag.merge(match, on=["airport", "date"], how="left")

severe_hours = flag[["thunder_h", "snow_h", "freezing_h"]].max(axis=1)
flag["is_event"] = flag["known_event"].notna()
flag["is_weather"] = flag["weather_covered"] & (
    (severe_hours >= WX_MIN_HOURS) | (flag["min_vis_mi"] < WX_MIN_VIS) | (flag["max_gust_kt"] >= WX_MIN_GUST))
flag["is_single_airline"] = ((flag["top_airline_cancel_share"] >= AIRLINE_SHARE)
                             & (flag["top_airline_cancels"] >= AIRLINE_MIN_CANCEL))
flag["is_network_wide"] = flag["n_other_flagged_same_day"] + 1 >= NETWORK_MIN_AIRPORTS
flag["explanation"] = np.select(
    [flag.is_event, flag.is_weather, flag.is_single_airline, flag.is_network_wide],
    ["known event", "weather", "single-airline", "network-wide"], default="unexplained")
flag = flag.sort_values("rank").reset_index(drop=True)

r3 = {c: 3 for c in ["late_share", "cancel_rate", "late_share_med", "cancel_rate_med",
                     "top_airline_cancel_share", "precip_in"]}
r1 = {c: 1 for c in ["mean_arr_delay", "mean_arr_delay_med"]}
r2 = {c: 2 for c in ZCOLS + ["score", "iforest_score"]}
keep_all = ["rank", "date", "airport", "n_sched", "n_cancel", "late_share", "cancel_rate", "mean_arr_delay",
            *ZCOLS, "score", "driver", "iforest_score", "iforest_flagged", "flagged_bal", "n_other_flagged_same_day",
            "top_cancel_airline", "top_airline_cancel_share", "weather_covered", "known_event", "explanation"]
out_flag = flag[keep_all].round({**r3, **r1, **r2})
out_flag["date"] = out_flag["date"].dt.date
out_flag.to_csv(OUT / "airport_days_top1pct.csv", index=False)

top = flag.head(N_TOP_ANNOTATE)
keep_top = ["rank", "date", "airport", "n_sched", "n_cancel",
            "late_share", "late_share_med", "cancel_rate", "cancel_rate_med", "mean_arr_delay", "mean_arr_delay_med",
            *ZCOLS, "score", "driver", "top_cancel_airline", "top_airline_cancels", "top_airline_cancel_share",
            "weather_covered", "thunder_h", "snow_h", "freezing_h", "min_vis_mi", "max_gust_kt", "precip_in",
            "n_other_flagged_same_day", "known_event", "explanation",
            "is_event", "is_weather", "is_single_airline", "is_network_wide"]
out_top = top[keep_top].round({**r3, **r1, **r2, "min_vis_mi": 2, "max_gust_kt": 0})
out_top["date"] = out_top["date"].dt.date
out_top.to_csv(OUT / "top30_annotated.csv", index=False)
expl_top = {k: int(v) for k, v in top["explanation"].value_counts().items()}
share_expl_top = float((top["explanation"] != "unexplained").mean())
expl_all = {k: int(v) for k, v in flag["explanation"].value_counts().items()}
share_expl_all = float((flag["explanation"] != "unexplained").mean())
log(f"top {N_TOP_ANNOTATE} explained: {share_expl_top:.0%} {expl_top}")
log(f"all flagged explained: {share_expl_all:.0%} {expl_all} "
    f"(weather covered on {flag.weather_covered.mean():.0%} of flagged days)")
print(out_top[["rank", "date", "airport", "n_sched", "late_share", "cancel_rate", "mean_arr_delay", "score",
               "driver", "top_cancel_airline", "n_other_flagged_same_day", "explanation"]].to_string(index=False),
      flush=True)

# ------------------------------------------------------------------------------ 7. pair inspection
# Compare each of the top 5 with (a) the airport-month medians and (b) a real typical day: same airport,
# same year and month, same weekday, not flagged, with the smallest sum of |z| (the most ordinary day).
days["abs_z"] = days[ZCOLS].abs().sum(axis=1, skipna=False)
pair_rows = []
for _, o in flag.head(N_PAIRS).iterrows():
    od = o["date"]
    cand = days[(days.airport == o["airport"]) & (days.date.dt.year == od.year) & (days.month == o["month"])
                & (days.date.dt.dayofweek == od.dayofweek) & ~days.flagged & days.abs_z.notna()]
    typ = cand.loc[cand.abs_z.idxmin()] if len(cand) else None
    for f in ["n_sched"] + FEATURES:
        pair_rows.append({
            "rank": int(o["rank"]), "airport": o["airport"], "date": od.date(),
            "typical_date": typ["date"].date() if typ is not None else None, "feature": f,
            "flagged_day": o[f], "typical_day": typ[f] if typ is not None else np.nan,
            "airport_month_median": o[f"{f}_med"],
        })
pairs = pd.DataFrame(pair_rows)
pairs["flagged_minus_median"] = pairs["flagged_day"] - pairs["airport_month_median"]
pairs = pairs.round(3)
pairs.to_csv(OUT / "pairs_top5.csv", index=False)
print(pairs.to_string(index=False), flush=True)

# ---------------------------------------------------------------------------------------- 8. figures
SHORT = {  # short labels for the time-series annotation, in file order
    0: "Elliott / WN", 1: "NOTAM", 2: "CrowdStrike", 3: "Ian", 4: "Idalia", 5: "Helene", 6: "Milton",
    7: "EWR radar", 8: "Jan-24 storms", 9: "Gulf snow", 10: "Fern", 11: "Shutdown cuts"}

# (a) histogram of scores
fig, ax = plt.subplots(figsize=(7, 3.6))
s = days["score"].clip(upper=60)
ax.hist(s, bins=240, color=BLUE, edgecolor="none")
ax.set_yscale("log")
ax.axvline(threshold, color=ORANGE, lw=1.5, ls="--")
ax.text(threshold + 0.6, ax.get_ylim()[1] * 0.3, f"top-1% threshold = {threshold:.1f}\n({n_flag:,} airport-days)",
        color=INK, fontsize=8, va="top")
ax.set_xlabel("outlier score = max robust z (late share, cancel rate, mean arrival delay); clipped at 60")
ax.set_ylabel("airport-days (log scale)")
ax.set_title(f"Distribution of outlier scores, {N:,} airport-days 2022-2026", loc="left")
fig.tight_layout()
fig.savefig(FIG / "outlier_score_hist.png")
plt.close(fig)

# (b) number of flagged airports per day, with known events
per_day = days.groupby("date")["flagged"].sum().reindex(
    pd.date_range(days.date.min(), days.date.max(), freq="D"), fill_value=0)
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(per_day.index, per_day.values, width=1.0, color=BLUE, edgecolor="none")
ymax = per_day.max() * 1.36
for k, (i, e) in enumerate(events.sort_values("start").iterrows()):   # stagger labels in date order
    st, en = pd.Timestamp(e["start"]), pd.Timestamp(e["end"]) + pd.Timedelta(days=1)
    ax.axvspan(st, en, color=ORANGE, alpha=0.18, lw=0)
    lvl = per_day.max() * (1.04 + 0.075 * (k % 4))
    ax.annotate(SHORT.get(i, e["event"][:12]), xy=(st, per_day.loc[st:en].max()), xytext=(st, lvl),
                fontsize=7, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
ax.set_ylim(0, ymax)
ax.set_xlim(per_day.index.min(), per_day.index.max())
ax.set_ylabel("airports flagged (top 1%)")
ax.set_title("Airports flagged per day; shaded = pre-registered known events", loc="left")
fig.tight_layout()
fig.savefig(FIG / "outlier_flagged_per_day.png")
plt.close(fig)

# (c) daily score at DEN (Dec 2022, Southwest meltdown) and ATL (Jul 2024, CrowdStrike / Delta)
examples = [("DEN", "2022-12-01", "2023-01-08", "2022-12-21", "2022-12-29", "DEN, Dec 2022 (Winter Storm Elliott + Southwest)"),
            ("ATL", "2024-07-05", "2024-08-04", "2024-07-19", "2024-07-24", "ATL, Jul 2024 (CrowdStrike outage + Delta)")]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
for ax, (ap, a0, a1, e0, e1, title) in zip(axes, examples):
    d = days[(days.airport == ap) & days.date.between(a0, a1)].sort_values("date")
    ax.axvspan(pd.Timestamp(e0), pd.Timestamp(e1), color=ORANGE, alpha=0.15, lw=0, label="known event")
    ax.plot(d.date, d.score, color=BLUE, marker="o", ms=3, label="outlier score")
    ax.axhline(threshold, color=ORANGE, ls="--", lw=1.2, label=f"top-1% threshold ({threshold:.1f})")
    fl_ = d[d.flagged]
    ax.scatter(fl_.date, fl_.score, s=36, color=ORANGE, zorder=3, edgecolor="white", lw=1, label="flagged")
    ax.set_title(title, loc="left")
    ax.set_ylabel("outlier score (max robust z)")
    ax.tick_params(axis="x", rotation=30)
axes[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "outlier_examples_den_atl.png")
plt.close(fig)

# (d) late share vs cancellation rate
fig, ax = plt.subplots(figsize=(6.5, 5))
nf = days[~days.flagged]
ax.scatter(nf.late_share, nf.cancel_rate, s=1, color=GREY, alpha=0.25, lw=0, rasterized=True,
           label=f"not flagged ({len(nf):,})")
ff = days[days.flagged]
ax.scatter(ff.late_share, ff.cancel_rate, s=5, color=ORANGE, alpha=0.8, lw=0, rasterized=True,
           label=f"flagged top 1% ({len(ff):,})")
ax.set_xlabel("late share (completed flights arriving >= 15 min late)")
ax.set_ylabel("cancellation rate")
ax.set_title("Airport-days: late share vs cancellation rate", loc="left")
ax.text(0.99, 0.99, f"not shown: {int(days.late_share.isna().sum())} days with < {MIN_COMPLETED} completed flights\n"
        f"({int(days.loc[days.late_share.isna(), 'flagged'].sum())} flagged)", transform=ax.transAxes,
        ha="right", va="top", fontsize=7, color=INK2)
ax.legend(frameon=False, markerscale=4, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "outlier_scatter_late_cancel.png")
plt.close(fig)
# (e) event detection: primary vs balanced, with matched controls and the 1% base rate
ee = event_eval.iloc[::-1].reset_index(drop=True)          # first event at the top
yy = np.arange(len(ee))
h = 0.38
fig, ax = plt.subplots(figsize=(9, 6.4))
ax.barh(yy + h / 2, ee["share_in_top1pct"], height=h, color=BLUE, edgecolor="white", lw=1,
        label="primary (pre-specified)")
ax.barh(yy - h / 2, ee["bal_share_in_top1pct"], height=h, color=ORANGE, edgecolor="white", lw=1,
        label="balanced (sensitivity)")
ax.scatter(ee["ctrl_share"], yy + h / 2, marker="D", s=22, color=INK, zorder=3,
           label="matched control share (same airports & dates, other years)")
ax.scatter(ee["bal_ctrl_share"], yy - h / 2, marker="D", s=22, color=INK, zorder=3)
ax.axvline(TOP_SHARE, color=INK2, ls="--", lw=1)
ax.text(TOP_SHARE + 0.005, len(ee) - 0.35, "1% base rate", fontsize=7, color=INK2)
labels = []
ee["short"] = [SHORT.get(i, e[:16]) for i, e in zip(event_eval.index[::-1], ee["event"])]
for _, r in ee.iterrows():
    tag = ",".join(t for t, c in [("P", r.detected_beyond_chance), ("B", r.bal_detected_beyond_chance)] if c)
    labels.append(f"{r.short} ({str(r.start)[:7]}, n={r.n_available})  [{tag or '-'}]")
ax.set_yticks(yy, labels, fontsize=7.5)
ax.set_xlim(0, 1.0)
ax.set_xlabel("share of the event's airport-days in the top 1%")
ax.set_title("Known events: share of airport-days in the top 1%, primary vs balanced score", loc="left")
fig.text(0.01, 0.01, "[P] / [B] = detected beyond chance by primary / balanced score: binomial p < 0.01 under the "
         "1% base rate and share above the matched control.", fontsize=7, color=INK2)
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "outlier_event_detection.png")
plt.close(fig)
log("figures written")

# --------------------------------------------------------------------------------------- 9. save
days.drop(columns=["abs_z"]).to_parquet(BIG / "airport_days_scored.parquet", index=False)


def sanity(ap: str, a0: str, a1: str) -> list[dict]:
    d = days[(days.airport == ap) & days.date.between(a0, a1)].sort_values("date")
    return [{"date": str(r.date.date()), "score": round(float(r.score), 2), "top_pct": round(float(r.top_pct), 3),
             "flagged": bool(r.flagged), "driver": r.driver} for r in d.itertuples()]


summary = {
    "n_airport_days": int(N), "n_airports": int(days.airport.nunique()),
    "date_range": [str(days.date.min().date()), str(days.date.max().date())],
    "min_sched": MIN_SCHED, "min_completed_for_late_and_delay": MIN_COMPLETED, "min_baseline_days": MIN_BASELINE_DAYS, "z_floors": FLOORS,
    "n_days_with_missing_late_delay_z": n_nan,
    "cancel_floor_binding_share": round(float((days["cancel_rate_mad"] < FLOORS["cancel_rate"]).mean()), 3),
    "top_share": TOP_SHARE, "n_flagged": n_flag, "score_threshold": round(threshold, 3),
    "flagged_driver_counts": {k: int(v) for k, v in days.loc[days.flagged, "driver"].value_counts().items()},
    "event_recall_top1pct": round(recall, 4), "event_lift": round(recall / TOP_SHARE, 2),
    "event_airport_days_available": int(n_uniq),
    "event_recall_excl_shutdown": round(recall_ns, 4), "event_lift_excl_shutdown": round(recall_ns / TOP_SHARE, 2),
    "events_total": int(len(event_eval)),
    "event_detection_criterion": "detected_beyond_chance = one-sided binomial p (hits >= observed | 1% base rate) "
                                 "< 0.01 AND share of event airport-days in the top 1% > matched-control share "
                                 "(same airports, same month-day range, other years 2022-2026 with data). "
                                 "any_hit (>= 1 airport-day in the top 1%) is kept for reference but is inflated "
                                 "by chance for events with many airport-days.",
    "events_detected_beyond_chance": int(event_eval.detected_beyond_chance.sum()),
    "detected_beyond_chance_events": event_eval.loc[event_eval.detected_beyond_chance, "event"].tolist(),
    "not_detected_beyond_chance_events": event_eval.loc[~event_eval.detected_beyond_chance, "event"].tolist(),
    "events_any_hit": int(event_eval.any_hit.sum()),
    "any_hit_events": event_eval.loc[event_eval.any_hit, "event"].tolist(),
    "nationwide_airports": busiest,
    "method_status": {
        "primary": "pre-specified in the proposal: max of robust z (per airport x calendar month, MAD floors "
                   "0.02 / 0.02 / 3 min); all tables and figures other than the balanced columns use it",
        "balanced": "sensitivity variant added after a design review (cancellation floor binds on most airport-days, "
                    "so the primary score is in practice a cancellation detector); NOT tuned on the known events"},
    "balanced_variant": {
        "definition": "each robust z divided by that feature's 99th percentile over all airport-days; "
                      "score_bal = max of the three rescaled z; flag top 1%",
        "z_p99": {k: round(v, 3) for k, v in P99.items()}, "score_threshold": round(threshold_bal, 4),
        "flagged_driver_counts": drv_bal,
        "overlap_with_primary_top1pct": ov_bal, "overlap_share": round(ov_bal / n_flag, 4),
        "jaccard_with_primary": round(jac_bal, 4), "spearman_with_primary": round(rho_bal, 4),
        "event_recall_top1pct": round(recall_bal, 4), "event_lift": round(recall_bal / TOP_SHARE, 2),
        "event_recall_excl_shutdown": round(recall_bal_ns, 4),
        "event_lift_excl_shutdown": round(recall_bal_ns / TOP_SHARE, 2),
        "events_detected_beyond_chance": int(event_eval.bal_detected_beyond_chance.sum()),
        "detected_beyond_chance_events": event_eval.loc[event_eval.bal_detected_beyond_chance, "event"].tolist(),
        "events_any_hit": int(event_eval.bal_any_hit.sum())},
    "iforest": {"n_estimators": 300, "random_state": C.SEED, "top1pct_overlap": overlap,
                "top1pct_overlap_share": round(overlap / n_flag, 4), "jaccard": round(jaccard, 4),
                "spearman": round(rho, 4), "iforest_top1pct_with_all_z_below_0": iso_low},
    "top30_explanations": expl_top, "top30_share_explained": round(share_expl_top, 3),
    "all_flagged_explanations": expl_all, "all_flagged_share_explained": round(share_expl_all, 3),
    "all_flagged_weather_covered_share": round(float(flag.weather_covered.mean()), 3),
    "explanation_rules": {"weather": f">= {WX_MIN_HOURS} h thunder/snow/freezing, or min visibility < "
                                     f"{WX_MIN_VIS} mi, or max gust >= {WX_MIN_GUST} kt (50 covered airports, local day)",
                          "single_airline": f">= {AIRLINE_SHARE:.0%} of cancellations from one airline and "
                                            f">= {AIRLINE_MIN_CANCEL} cancellations",
                          "network_wide": f">= {NETWORK_MIN_AIRPORTS} airports flagged that date",
                          "priority": "known event > weather > single-airline > network-wide > unexplained"},
    "sanity_DEN_2022_12_20_30": sanity("DEN", "2022-12-20", "2022-12-30"),
    "sanity_ATL_2024_07_18_25": sanity("ATL", "2024-07-18", "2024-07-25"),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps({k: summary[k] for k in ["sanity_DEN_2022_12_20_30", "sanity_ATL_2024_07_18_25"]}, indent=1))
log("done")
