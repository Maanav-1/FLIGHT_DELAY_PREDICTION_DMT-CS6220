"""Over- and underfitting checks.

For each model family we compare three scores while varying model capacity or training-set size:
  * train      - rows the model was fitted on (in-sample)
  * holdout    - random 5% of training *days* never used for fitting (same period as training)
  * validation - the 2025 year (later period)
train >> holdout means overfitting; holdout >> validation means the world changed between periods
(drift), not overfitting; low scores everywhere mean underfitting.

Outputs: results/overfitting.json, results/figures/overfit_curves.png
Usage:   python src/overfitting.py [--plot-only]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import lightgbm as lgb  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from modeling import CATEGORICAL, feature_columns, load_split, log, to_matrix, write_json  # noqa: E402

FEATS = feature_columns()
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
SMALL = C.SMOKE
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def plot(ov: dict) -> None:
    """2 x 2 figure: training vs held-out days vs 2025 for each capacity / data-size curve."""
    plt.rcParams.update({"font.size": 12})
    styles = {"train": ("#C44E52", "-", "training rows"), "holdout": ("#4C72B0", "-", "held-out training days"),
              "validation": ("#55A868", "--", "validation (2025)")}
    panels = [("lgbm_rounds", "rounds", "LightGBM: boosting rounds", "rounds (final model)", True),
              ("lgbm_capacity", "num_leaves", "LightGBM: leaves per tree (no regularisation)", "leaves", True),
              ("lgbm_learning_curve", "train_rows", "LightGBM: training-set size", "training rows", True),
              ("rf_depth", "max_depth", "Random forest: tree depth", "max depth", False)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (key, x, title, xlabel, logx) in zip(axes.ravel(), panels):
        d = pd.DataFrame(ov[key])
        if "note" in d:                      # the full-data point is reported, not drawn
            d = d[d["note"].isna()]
        xs = d[x] if logx else np.arange(len(d))
        for k, (col, ls, lab) in styles.items():
            ax.plot(xs, d[k], ls, color=col, marker="o", ms=4, label=lab)
        if logx:
            ax.set_xscale("log")
        else:
            ax.set_xticks(xs, d[x].astype(str))
        ax.set(title=title, xlabel=xlabel, ylabel="ROC-AUC")
    axes[0, 0].legend(frameon=False)
    plt.tight_layout()
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(C.FIGURES / "overfit_curves.png")
    plt.close()


if "--plot-only" in sys.argv:                # redraw from results/overfitting.json, no training
    plot(json.loads((C.RESULTS / "overfitting.json").read_text()))
    raise SystemExit

best = json.loads((C.RESULTS / "models" / "lgbm_params.json").read_text())
params = {**best["params"], "learning_rate": 0.1, "num_threads": THREADS, "verbose": -1}

n = (lambda big, small: small if SMALL else big)
tr_all = load_split("train", FEATS, sample=n(3_000_000, 30_000), seed=11)
ho = load_split("train_holdout", FEATS, sample=n(1_000_000, 10_000), seed=12)
va = load_split("val", FEATS, sample=n(1_000_000, 10_000), seed=13)
Xho, Xva = to_matrix(ho, FEATS), to_matrix(va, FEATS)
yho, yva = ho.label.values, va.label.values
report = {}
C.FIGURES.mkdir(parents=True, exist_ok=True)


def scores(pred_fn, Xtr, ytr):
    return {"train": roc_auc_score(ytr, pred_fn(Xtr)), "holdout": roc_auc_score(yho, pred_fn(Xho)),
            "validation": roc_auc_score(yva, pred_fn(Xva))}


# 1. LightGBM: number of boosting rounds of the final model (scored on a 1M in-sample subset)
final = lgb.Booster(model_file=str(C.MODELS / "lgbm.txt"))
tr_in = load_split("train", FEATS, sample=n(1_000_000, 10_000), seed=1)
Xtr_in = to_matrix(tr_in, FEATS)
rounds = sorted({int(r) for r in np.unique(np.geomspace(10, final.num_trees(), 12).astype(int))} | {final.num_trees()})
curve = []
for r in rounds:
    curve.append({"rounds": r, **scores(lambda X: final.predict(X, num_iteration=r), Xtr_in, tr_in.label.values)})
    log(f"rounds {r}: {curve[-1]}")
report["lgbm_rounds"] = curve

# 2. LightGBM: capacity (leaves per tree) with everything else fixed
Xtr, ytr = to_matrix(tr_all, FEATS), tr_all.label.values
dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
cap = []
for leaves in [2, 8, 32, 128, 512, 2048, 8192]:
    p = {**params, "num_leaves": leaves, "min_data_in_leaf": 5, "lambda_l2": 0, "feature_fraction": 1.0,
         "bagging_fraction": 1.0, "max_depth": -1}
    b = lgb.train(p, dtr, num_boost_round=n(300, 30))
    cap.append({"num_leaves": leaves, **scores(b.predict, Xtr, ytr)})
    log(f"leaves {leaves}: {cap[-1]}")
report["lgbm_capacity"] = cap

# 3. LightGBM: learning curve (training-set size), tuned parameters, early stopping on validation
lc = []
for size in [n(s, min(s, 30_000)) for s in (10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000)]:
    sub = tr_all.iloc[:size]
    Xs = to_matrix(sub, FEATS)
    b = lgb.train(params, lgb.Dataset(Xs, sub.label.values), num_boost_round=3000,
                  valid_sets=[lgb.Dataset(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
    lc.append({"train_rows": size, "rounds": b.best_iteration,
               **scores(lambda X: b.predict(X, num_iteration=b.best_iteration), Xs, sub.label.values)})
    log(f"size {size}: {lc[-1]}")
final_json = json.loads((C.RESULTS / "models" / "lgbm.json").read_text())
lc.append({"train_rows": int(json.loads((C.RESULTS / "feature_list.json").read_text())["rows"]["train"]),
           "rounds": final_json["best_iteration"], "train": final_json["train_eval"]["roc_auc"],
           "holdout": final_json["train_holdout"]["roc_auc"], "validation": final_json["val"]["roc_auc"],
           "note": "final model (validation = full 2025)"})
report["lgbm_learning_curve"] = lc

# 4. Random forest: tree depth
from sklearn.ensemble import RandomForestClassifier  # noqa: E402


def rf_frame(X):
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = X[c].cat.codes.replace(-1, np.nan).astype("float32")
    return X


rf_n = n(500_000, 20_000)
Xrf, yrf = rf_frame(Xtr.iloc[:rf_n]), ytr[:rf_n]
Xho_rf, Xva_rf = rf_frame(Xho), rf_frame(Xva)
depth = []
for d in [2, 4, 8, 12, 16, 24, None]:
    m = RandomForestClassifier(n_estimators=60, max_depth=d, min_samples_leaf=1, max_features="sqrt",
                               max_samples=0.5, n_jobs=THREADS, random_state=C.SEED).fit(Xrf, yrf)
    depth.append({"max_depth": d if d else "unlimited",
                  "train": roc_auc_score(yrf, m.predict_proba(Xrf)[:, 1]),
                  "holdout": roc_auc_score(yho, m.predict_proba(Xho_rf)[:, 1]),
                  "validation": roc_auc_score(yva, m.predict_proba(Xva_rf)[:, 1])})
    log(f"rf depth {d}: {depth[-1]}")
    del m
report["rf_depth"] = depth
write_json(C.RESULTS / "overfitting.json", report)

plot(report)
log("done")
