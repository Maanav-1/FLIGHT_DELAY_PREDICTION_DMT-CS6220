"""How much does each feature group add?

LightGBM with the tuned parameters is retrained on a 3M-row training sample using (a) growing sets of
feature groups and (b) all groups minus one. Scores are reported on validation and test; no choice is
made from the test scores.

Outputs: results/tables/ablation.csv, results/figures/ablation.png  (--plot-only redraws the figure from the table)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import lightgbm as lgb  # noqa: E402
from sklearn.metrics import roc_auc_score, average_precision_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from modeling import feature_columns, load_split, log, to_matrix  # noqa: E402

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
C.FIGURES.mkdir(parents=True, exist_ok=True)
SMALL = C.SMOKE


def compute() -> pd.DataFrame:
    best = json.loads((C.RESULTS / "models" / "lgbm_params.json").read_text())
    params = {**best["params"], "learning_rate": 0.1, "num_threads": THREADS, "verbose": -1}
    ALL = feature_columns()
    tr = load_split("train", ALL, sample=30_000 if SMALL else 3_000_000, seed=21)
    va = load_split("val", ALL, sample=10_000 if SMALL else 1_500_000, seed=22)
    te = load_split("test", ALL)

    order = ["schedule", "history", "aircraft", "realtime", "weather"]
    names = {"schedule": "schedule", "history": "+ history", "aircraft": "+ incoming aircraft",
             "realtime": "+ real-time airport/airline delays", "weather": "+ weather"}
    configs = [("cumulative", names[g], order[:i + 1]) for i, g in enumerate(order)]
    configs += [("leave one out", f"all except {g}", [x for x in order if x != g]) for g in order]

    rows = []
    for kind, label, groups in configs:
        feats = feature_columns(groups)
        dtr = lgb.Dataset(to_matrix(tr, feats), tr.label.values)
        dva = lgb.Dataset(to_matrix(va, feats), va.label.values, reference=dtr)
        b = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        pv = b.predict(to_matrix(va, feats), num_iteration=b.best_iteration)
        pt = b.predict(to_matrix(te, feats), num_iteration=b.best_iteration)
        rows.append({"kind": kind, "features": label, "groups": "+".join(groups), "n_features": len(feats),
                     "rounds": b.best_iteration, "val_roc_auc": roc_auc_score(va.label, pv),
                     "test_roc_auc": roc_auc_score(te.label, pt), "test_pr_auc": average_precision_score(te.label, pt)})
        log(rows[-1])
    res = pd.DataFrame(rows)
    (C.RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    res.to_csv(C.RESULTS / "tables" / "ablation.csv", index=False)

    return res


def plot(res: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    cum = res[res.kind == "cumulative"]
    short = {"+ real-time airport/airline delays": "+ real-time delays"}
    ax[0].plot([short.get(x, x) for x in cum.features], cum.val_roc_auc, marker="o")
    ax[0].set(title="Adding feature groups one at a time (validation 2025)", ylabel="ROC-AUC")
    ax[0].tick_params(axis="x", rotation=20)
    loo = res[res.kind == "leave one out"]
    full = cum.val_roc_auc.iloc[-1]
    ax[1].barh(loo.features, full - loo.val_roc_auc, color="#C44E52")
    ax[1].set(title="Drop in validation ROC-AUC when one group is removed", xlabel="ROC-AUC lost")
    plt.tight_layout()
    plt.savefig(C.FIGURES / "ablation.png")
    plt.close()


if __name__ == "__main__":
    res = pd.read_csv(C.RESULTS / "tables" / "ablation.csv") if "--plot-only" in sys.argv else compute()
    plot(res)
    log("done")
