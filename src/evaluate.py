"""Score every final model once on the 2026 test months and analyse where the best model succeeds or fails.

Outputs: results/tables/*.csv, results/evaluation.json, results/figures/eval_*.png
Usage:   python src/evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from modeling import feature_columns, log, metrics, to_matrix, write_json  # noqa: E402

MODELS = {"majority": "Always 'on time'", "route_rate": "Route's recent late rate", "logreg": "Logistic regression",
          "rf": "Random forest", "lgbm": "LightGBM"}
BEST = "lgbm"
TABLES = C.RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
C.FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
AIRLINES = {"WN": "Southwest", "DL": "Delta", "AA": "American", "OO": "SkyWest", "UA": "United", "YX": "Republic",
            "MQ": "Envoy", "AS": "Alaska", "B6": "JetBlue", "OH": "PSA", "NK": "Spirit", "F9": "Frontier",
            "9E": "Endeavor", "G4": "Allegiant", "HA": "Hawaiian", "YV": "Mesa", "QX": "Horizon"}


def preds(model: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(C.MODELS / f"preds_{model}_{split}.parquet")


def threshold(model: str) -> float:
    if model == "majority":
        return 2.0                       # "always on time": never predicts late
    return json.loads((C.RESULTS / "models" / f"{model}.json").read_text())["threshold_from_val"]


# ------------------------------------------------------------------------------------------ 1. overall metrics
rows = []
for m in MODELS:
    thr = threshold(m)
    for split in ("train_eval", "train_holdout", "val", "test"):
        d = preds(m, split)
        rows.append({"model": m, "name": MODELS[m], "split": split, **metrics(d.label.values, d.p.values, thr)})
overall = pd.DataFrame(rows)
overall.to_csv(TABLES / "metrics_all_splits.csv", index=False)
test_tbl = overall[overall.split == "test"].set_index("model")
log("test metrics:\n" + test_tbl[["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "brier"]]
    .round(4).to_string())

# Day-level bootstrap (flights on the same day are correlated) for test ROC-AUC.
test = {m: preds(m, "test") for m in MODELS}
info = pd.read_parquet(C.FEATURES / "test.parquet", columns=["fid", "FlightDate"])
base = test[BEST][["fid", "label"]].merge(info, on="fid")
for m in ("route_rate", "logreg", "rf", "lgbm"):
    base[m] = test[m].set_index("fid").loc[base.fid, "p"].values
days = base.FlightDate.unique()
rng = np.random.default_rng(C.SEED)
by_day = {d: idx for d, idx in base.groupby("FlightDate").indices.items()}
boot = []
for b in range(200):
    pick = rng.choice(days, size=len(days), replace=True)
    idx = np.concatenate([by_day[d] for d in pick])
    y = base.label.values[idx]
    boot.append({m: roc_auc_score(y, base[m].values[idx]) for m in ("route_rate", "logreg", "rf", "lgbm")})
boot = pd.DataFrame(boot)
ci = {m: [float(boot[m].quantile(0.025)), float(boot[m].quantile(0.975))] for m in boot}
diff = boot["lgbm"] - boot["route_rate"]
ci["lgbm_minus_route_rate"] = [float(diff.quantile(0.025)), float(diff.quantile(0.975))]
log(f"bootstrap 95% CIs (test ROC-AUC): {ci}")

# ROC and precision-recall curves on test
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for m in ("route_rate", "logreg", "rf", "lgbm"):
    d = test[m]
    fpr, tpr, _ = roc_curve(d.label, d.p)
    ax[0].plot(fpr, tpr, label=f"{MODELS[m]} ({test_tbl.loc[m, 'roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(d.label, d.p)
    ax[1].plot(rc, pr, label=f"{MODELS[m]} ({test_tbl.loc[m, 'pr_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=1, label="Always 'on time' (0.500)")
ax[0].set(title="ROC curve (test, Jan-Aug 2026)", xlabel="false positive rate", ylabel="true positive rate")
ax[1].axhline(test_tbl.loc["majority", "late_share"], color="k", ls=":", lw=1, label="share of late flights")
ax[1].set(title="Precision-recall curve (test)", xlabel="recall (share of late flights caught)", ylabel="precision")
for a in ax:
    a.legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig(C.FIGURES / "eval_roc_pr.png")
plt.close()

# Calibration of the best model
cal = []
for split in ("val", "test"):
    d = preds(BEST, split)
    d["bin"] = pd.qcut(d.p, 20, labels=False, duplicates="drop")
    g = d.groupby("bin").agg(predicted=("p", "mean"), observed=("label", "mean"), n=("p", "size")).reset_index()
    g["split"] = split
    cal.append(g)
cal = pd.concat(cal)
cal.to_csv(TABLES / "calibration.csv", index=False)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
for split, g in cal.groupby("split"):
    ax.plot(g.predicted, g.observed, marker="o", ms=3, label=split)
ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.set(title="Calibration of LightGBM", xlabel="predicted probability of being late", ylabel="observed share late")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(C.FIGURES / "eval_calibration.png")
plt.close()

# ------------------------------------------------------------------------------------------ 2. per-group quality
cols = ["fid", "FlightDate", "airline", "origin", "dest", "dep_hour", "month", "distance", "label",
        "prev_status", "prev_dep_delay_known", "rt_origin_dep_delay_mean", "wx_origin_available",
        "wx_origin_thunder_3h", "wx_origin_snow_3h", "wx_origin_freezing_3h", "wx_origin_ceiling_ft",
        "wx_origin_visibility_mi", "wx_dest_thunder_3h", "dep_delay", "arr_delay", "CarrierDelay", "WeatherDelay",
        "NASDelay", "SecurityDelay", "LateAircraftDelay", "hist_route_rate90"]
df = pd.read_parquet(C.FEATURES / "test.parquet", columns=cols)
df = df.merge(test[BEST][["fid", "p"]], on="fid").merge(
    test["route_rate"][["fid", "p"]].rename(columns={"p": "p_route"}), on="fid")
thr = threshold(BEST)
hubs = (pd.read_parquet(C.FEATURES / "train.parquet", columns=["origin"]).origin.value_counts().head(30).index)
df["airline_name"] = df.airline.map(AIRLINES).fillna(df.airline)
df["airport_size"] = np.where(df.origin.isin(hubs), "30 busiest airports", "other airports")
df["dep_time"] = pd.cut(df.dep_hour, [-1, 4, 8, 12, 16, 20, 23],
                        labels=["00-04", "05-08", "09-12", "13-16", "17-20", "21-23"]).astype(str)
df["distance_band"] = pd.cut(df.distance, [0, 500, 1000, 2000, 6000],
                             labels=["< 500 mi", "500-1000 mi", "1000-2000 mi", "> 2000 mi"]).astype(str)
df["origin_weather"] = np.select(
    [df.wx_origin_available != 1, df.wx_origin_thunder_3h > 0,
     (df.wx_origin_snow_3h > 0) | (df.wx_origin_freezing_3h > 0),
     (df.wx_origin_ceiling_ft < 1000) | (df.wx_origin_visibility_mi < 3)],
    ["not covered", "thunderstorm", "snow / freezing", "low cloud / poor visibility"], "normal")
df["aircraft_status"] = df.prev_status.map({0: "previous flight not yet due", 1: "previous flight departed",
                                            2: "previous flight due, not departed", 3: "previous flight cancelled"}
                                           ).fillna("no previous flight found")
df["month_name"] = pd.to_datetime(df.month, format="%m").dt.strftime("%m %b")


def group_table(col: str) -> pd.DataFrame:
    out = []
    for g, d in df.groupby(col, observed=True):
        if len(d) < 2000:
            continue
        m = metrics(d.label.values, d.p.values, thr)
        out.append({"group_by": col, "group": g, "n": m["n"], "late_share": m["late_share"], "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"], "recall": m["recall"], "precision": m["precision"], "f1": m["f1"],
                    "route_rate_auc": roc_auc_score(d.label, d.p_route) if d.label.nunique() > 1 else np.nan})
    return pd.DataFrame(out)


top_airports = df.origin.value_counts().head(15).index
df["origin_top15"] = np.where(df.origin.isin(top_airports), df.origin, "other")
groups = pd.concat([group_table(c) for c in ("airline_name", "origin_top15", "airport_size", "dep_time", "month_name",
                                              "distance_band", "origin_weather", "aircraft_status")])
groups.to_csv(TABLES / "groups_test.csv", index=False)
log("per-group test quality (LightGBM):\n" + groups.round(3).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (col, title) in zip(axes.ravel(), [("airline_name", "Airline"), ("dep_time", "Scheduled departure time"),
                                           ("month_name", "Month (2026)"), ("distance_band", "Distance"),
                                           ("origin_weather", "Weather at origin (last 3 h before t0)"),
                                           ("aircraft_status", "Incoming aircraft at t0")]):
    g = groups[groups.group_by == col].sort_values("roc_auc")
    ax.barh(g.group.astype(str), g.roc_auc, color="#4C72B0", label="LightGBM")
    ax.scatter(g.route_rate_auc, g.group.astype(str), color="#C44E52", zorder=3, s=14, label="route baseline")
    ax.set(title=title, xlabel="ROC-AUC", xlim=(0.5, 1.0))
    ax.axvline(test_tbl.loc[BEST, "roc_auc"], color="k", ls=":", lw=1)
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(C.FIGURES / "eval_groups.png")
plt.close()

# ------------------------------------------------------------------------------------------ 3. errors
causes = ["CarrierDelay", "LateAircraftDelay", "NASDelay", "WeatherDelay", "SecurityDelay"]
late = df[df.label == 1].copy()
late["main_cause"] = late[causes].idxmax(axis=1)
miss = late[late.p < 0.15]
caught = late[late.p >= thr]
cause_tbl = pd.DataFrame({
    "all late flights": late.main_cause.value_counts(normalize=True),
    "caught (p >= threshold)": caught.main_cause.value_counts(normalize=True),
    "confident misses (p < 0.15)": miss.main_cause.value_counts(normalize=True)}).fillna(0).round(4)
cause_tbl.to_csv(TABLES / "errors_by_cause.csv")
ontime = df[df.label == 0]
false_alarm = ontime[ontime.p > 0.6]
err_summary = {
    "late_flights": len(late), "confident_misses": len(miss), "confident_miss_share_of_late": len(miss) / len(late),
    "median_arr_delay_missed": float(miss.arr_delay.median()), "median_arr_delay_caught": float(caught.arr_delay.median()),
    "on_time_flights": len(ontime), "confident_false_alarms": len(false_alarm),
    "false_alarm_share_of_on_time": len(false_alarm) / len(ontime),
    "false_alarms_median_dep_delay": float(false_alarm.dep_delay.median()),
    "false_alarms_share_departed_late_15": float((false_alarm.dep_delay >= 15).mean()),
}
log(f"error analysis: {err_summary}\n{cause_tbl}")
show = ["FlightDate", "airline", "origin", "dest", "dep_hour", "p", "label", "dep_delay", "arr_delay",
        "prev_status", "prev_dep_delay_known", "rt_origin_dep_delay_mean", "wx_origin_thunder_3h", "wx_dest_thunder_3h"]
examples = pd.concat([
    miss.sort_values("arr_delay", ascending=False).head(6)[show + causes].assign(kind="missed: late but p < 0.15"),
    false_alarm.sort_values("p", ascending=False).head(6)[show + causes].assign(kind="false alarm: on time but p > 0.6"),
    caught.sort_values("p", ascending=False).head(4)[show + causes].assign(kind="correct: late and high p")])
examples.to_csv(TABLES / "error_examples.csv", index=False)

# ------------------------------------------------------------------------------------------ 4. what the model uses
import lightgbm as lgb  # noqa: E402

booster = lgb.Booster(model_file=str(C.MODELS / "lgbm.txt"))
feats = feature_columns()
fg = json.loads((C.RESULTS / "feature_list.json").read_text())["feature_groups"]
group_of = {f: g for g, fs in fg.items() for f in fs}
smp = pd.read_parquet(C.FEATURES / "test.parquet", columns=feats + ["label"]).sample(50_000 if not C.SMOKE else 20_000, random_state=C.SEED)
contrib = booster.predict(to_matrix(smp, feats), pred_contrib=True)[:, :-1]
shap_imp = pd.Series(np.abs(contrib).mean(axis=0), index=feats).sort_values(ascending=False)
gain = pd.Series(booster.feature_importance("gain"), index=feats)
imp = pd.DataFrame({"mean_abs_shap": shap_imp, "gain_share": gain / gain.sum()})
imp["group"] = imp.index.map(group_of)
imp.sort_values("mean_abs_shap", ascending=False).to_csv(TABLES / "feature_importance.csv")
grp_imp = imp.groupby("group").mean_abs_shap.sum().sort_values(ascending=False)
log("SHAP importance by group:\n" + (grp_imp / grp_imp.sum()).round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
top = shap_imp.head(20)[::-1]
palette = {"schedule": "#4C72B0", "history": "#55A868", "aircraft": "#C44E52", "realtime": "#8172B2",
           "weather": "#CCB974"}
ax[0].barh(top.index, top.values, color=[palette[group_of[f]] for f in top.index])
ax[0].set(title="Top 20 features (mean |SHAP|, log-odds)", xlabel="mean absolute contribution")
ax[1].bar(grp_imp.index, grp_imp.values / grp_imp.sum(), color=[palette[g] for g in grp_imp.index])
ax[1].set(title="Contribution by feature group", ylabel="share of total")
ax[1].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(C.FIGURES / "eval_importance.png")
plt.close()

# Partial-dependence style view: average SHAP of a feature by its value
dep = {}
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, f, bins in zip(axes, ["dep_hour", "prev_dep_delay_known", "rt_origin_dep_delay_mean", "hist_flightno_rate90"],
                       [np.arange(-0.5, 24.5, 1), [-60, -5, 0, 5, 15, 30, 60, 120, 240, 2000],
                        [-30, 0, 5, 10, 15, 20, 30, 45, 60, 1000], np.linspace(0, 0.8, 17)]):
    j = feats.index(f)
    s = pd.DataFrame({"x": smp[f].values, "c": contrib[:, j]}).dropna()
    s["b"] = pd.cut(s.x, bins)
    g = s.groupby("b", observed=True).agg(x=("x", "median"), c=("c", "mean"), n=("c", "size"))
    g = g[g.n >= 200]
    ax.plot(g.x, g.c, marker="o", ms=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(title=f, ylabel="avg. SHAP (log-odds)")
    dep[f] = g.reset_index(drop=True).round(4).to_dict(orient="list")
plt.tight_layout()
plt.savefig(C.FIGURES / "eval_dependence.png")
plt.close()

write_json(C.RESULTS / "evaluation.json", {
    "test": test_tbl.drop(columns=["name", "split"]).round(5).to_dict(orient="index"),
    "bootstrap_ci_test_auc": ci, "errors": err_summary,
    "group_importance_share": (grp_imp / grp_imp.sum()).round(4).to_dict(),
    "top_features": shap_imp.head(15).round(5).to_dict(), "dependence": dep,
})
log("done")
