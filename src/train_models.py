"""Train and tune one family of models; save predictions for the validation, test and holdout sets.

    python src/train_models.py baselines | logreg | rf | lgbm

All tuning decisions use the 2025 validation year only. Test predictions are written to disk but not
scored here (src/evaluate.py does that once, after every model is final).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from modeling import (CATEGORICAL, Clip, best_f1_threshold, feature_columns, load_split, log, metrics,  # noqa: E402
                      save_predictions, to_matrix, write_json)

FEATS = feature_columns()
NUM = [c for c in FEATS if c not in CATEGORICAL]
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
OUT = C.RESULTS / "models"
SMALL = C.SMOKE  # smoke test: tiny samples

N_TUNE_TRAIN = 3_000_000 if not SMALL else 20_000
N_TUNE_VAL = 1_500_000 if not SMALL else 10_000
N_TRAIN_EVAL = 1_000_000 if not SMALL else 10_000


def eval_sets(fit_rows: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Data used to report scores: rows the model was fitted on (in-sample), held-out training days,
    validation year. Models fitted on a sample pass that sample, so 'train_eval' is truly in-sample."""
    if fit_rows is None:
        train_eval = load_split("train", FEATS, sample=N_TRAIN_EVAL, seed=1)
    else:
        train_eval = fit_rows.sample(n=min(N_TRAIN_EVAL, len(fit_rows)), random_state=1).reset_index(drop=True)
    return {"train_eval": train_eval, "train_holdout": load_split("train_holdout", FEATS),
            "val": load_split("val", FEATS)}


def finish(model: str, predict, extra: dict | None = None, fit_rows: pd.DataFrame | None = None,
           threshold: float | None = None) -> None:
    """Predict every evaluation split, pick the F1-optimal threshold on validation, save everything."""
    sets = eval_sets(fit_rows)
    sets["test"] = load_split("test", FEATS)
    preds = {}
    for name, df in sets.items():
        preds[name] = predict(df)
        save_predictions(model, name, df, preds[name])
        log(f"{model}: predicted {name} ({len(df):,} rows)")
    thr = threshold if threshold is not None else best_f1_threshold(sets["val"]["label"].values, preds["val"])
    report = {s: metrics(sets[s]["label"].values, preds[s], thr) for s in ("train_eval", "train_holdout", "val")}
    report["threshold_from_val"] = thr
    report.update(extra or {})
    write_json(OUT / f"{model}.json", report)
    log(f"{model}: val ROC-AUC {report['val']['roc_auc']:.4f} | holdout {report['train_holdout']['roc_auc']:.4f} "
        f"| train {report['train_eval']['roc_auc']:.4f}")


# ------------------------------------------------------------------------------------------- baselines
def run_baselines() -> None:
    p0 = float(pd.read_parquet(C.FEATURES / "train.parquet", columns=["label"])["label"].mean())
    finish("majority", lambda df: np.full(len(df), p0),
           {"description": "always predict 'on time' (score = training late share, never above threshold)",
            "train_late_share": p0}, threshold=2.0)
    finish("route_rate", lambda df: df["hist_route_rate90"].fillna(df["hist_network_rate90"]).fillna(p0).values,
           {"description": "late share of the route over days d-91..d-2 (smoothed)"})


# ------------------------------------------------------------------------------------------- logistic regression
def run_logreg() -> None:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    onehot = CATEGORICAL + ["dep_hour", "month", "day_of_week"]

    def frame(df):
        X = df[NUM].astype("float32")
        for c in onehot:
            X[f"oh_{c}"] = df[c].astype(str)
        return X

    def build(c_value):
        pre = ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                              ("clip", Clip()), ("scale", StandardScaler())]), NUM),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=500),
             [f"oh_{c}" for c in onehot]),
        ], sparse_threshold=1.0)
        return Pipeline([("pre", pre), ("lr", LogisticRegression(C=c_value, max_iter=1000, tol=1e-4))])

    tr = load_split("train", FEATS, sample=N_TUNE_TRAIN)
    va = load_split("val", FEATS, sample=N_TUNE_VAL, seed=2)
    Xtr, Xva = frame(tr), frame(va)
    search = []
    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0):
        m = build(c_value).fit(Xtr, tr["label"].values)
        auc = metrics(va["label"].values, m.predict_proba(Xva)[:, 1], 0.5)["roc_auc"]
        search.append({"C": c_value, "val_roc_auc": auc, "iterations": int(m["lr"].n_iter_[0])})
        log(f"logreg C={c_value}: val ROC-AUC {auc:.4f} ({search[-1]['iterations']} iterations)")
        if best is None or auc > best[1]:
            best = (m, auc, c_value)
    model = best[0]
    import joblib
    C.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, C.MODELS / "logreg.joblib")
    finish("logreg", lambda df: model.predict_proba(frame(df))[:, 1],
           {"search": search, "best_C": best[2], "train_rows": len(tr)}, fit_rows=tr)


# ------------------------------------------------------------------------------------------- random forest
def run_rf() -> None:
    from sklearn.ensemble import RandomForestClassifier

    def frame(df):
        X = to_matrix(df, FEATS)
        for c in CATEGORICAL:                       # integer codes; unseen levels -> NaN
            X[c] = X[c].cat.codes.replace(-1, np.nan).astype("float32")
        return X

    def predict(model, df, chunk=500_000):
        X = frame(df)
        return np.concatenate([model.predict_proba(X.iloc[i:i + chunk])[:, 1] for i in range(0, len(X), chunk)])

    tr = load_split("train", FEATS, sample=1_000_000 if not SMALL else 20_000)
    va = load_split("val", FEATS, sample=N_TUNE_VAL, seed=2)
    Xtr = frame(tr)
    grid = [{"max_depth": 12, "min_samples_leaf": 100}, {"max_depth": 20, "min_samples_leaf": 100},
            {"max_depth": None, "min_samples_leaf": 200}, {"max_depth": None, "min_samples_leaf": 50}]
    search, best = [], None
    for g in grid:
        m = RandomForestClassifier(n_estimators=100, max_features="sqrt", max_samples=0.5, n_jobs=THREADS,
                                   random_state=C.SEED, **g).fit(Xtr, tr["label"].values)
        auc = metrics(va["label"].values, predict(m, va), 0.5)["roc_auc"]
        search.append({**g, "val_roc_auc": auc})
        log(f"rf {g}: val ROC-AUC {auc:.4f}")
        if best is None or auc > best[1]:
            best = (g, auc)
        del m
    n_final = 3_000_000 if not SMALL else 20_000
    tr = load_split("train", FEATS, sample=n_final, seed=3)
    model = RandomForestClassifier(n_estimators=300, max_features="sqrt", max_samples=0.5, n_jobs=THREADS,
                                   random_state=C.SEED, **best[0]).fit(frame(tr), tr["label"].values)
    log(f"rf: final model on {len(tr):,} rows")
    imp = pd.Series(model.feature_importances_, index=FEATS).sort_values(ascending=False)
    finish("rf", lambda df: predict(model, df),
           {"search": search, "best": best[0], "train_rows": len(tr),
            "impurity_importance_top20": imp.head(20).round(5).to_dict()}, fit_rows=tr)


# ------------------------------------------------------------------------------------------- LightGBM
def run_lgbm() -> None:
    import lightgbm as lgb

    tr = load_split("train", FEATS, sample=N_TUNE_TRAIN)
    va = load_split("val", FEATS, sample=N_TUNE_VAL, seed=2)
    dtr = lgb.Dataset(to_matrix(tr, FEATS), tr["label"].values, free_raw_data=False)
    dva = lgb.Dataset(to_matrix(va, FEATS), va["label"].values, reference=dtr, free_raw_data=False)

    rng = np.random.default_rng(C.SEED)
    space = {"num_leaves": [63, 127, 255, 511, 1023], "min_data_in_leaf": [50, 200, 500, 1000, 2000],
             "feature_fraction": [0.5, 0.7, 0.9], "bagging_fraction": [0.7, 0.9], "lambda_l2": [0, 1, 10, 50],
             "cat_smooth": [10, 50], "min_data_per_group": [100, 500]}
    base = {"objective": "binary", "metric": "auc", "learning_rate": 0.1, "bagging_freq": 1, "verbose": -1,
            "num_threads": THREADS, "seed": C.SEED, "max_bin": 255}
    n_trials = 20 if not SMALL else 3
    search, best = [], None
    for i in range(n_trials):
        params = {**base, **{k: v[rng.integers(len(v))] for k, v in space.items()}}
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        booster = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
        auc = booster.best_score["valid_0"]["auc"]
        search.append({**{k: params[k] for k in space}, "best_iteration": booster.best_iteration,
                       "val_roc_auc": auc})
        log(f"lgbm trial {i + 1}/{n_trials}: AUC {auc:.4f} at {booster.best_iteration} rounds "
            f"{ {k: params[k] for k in space} }")
        if best is None or auc > best[1]:
            best = (params, auc)
    del dtr, tr

    # Final model: all training rows (holdout days excluded), smaller learning rate, early stopping on 2025.
    final_params = {**best[0], "learning_rate": 0.05}
    full = load_split("train", FEATS)
    log(f"lgbm: final training on {len(full):,} rows")
    dfull = lgb.Dataset(to_matrix(full, FEATS), full["label"].values)
    dva = lgb.Dataset(to_matrix(va, FEATS), va["label"].values, reference=dfull)
    evals = {}
    booster = lgb.train(final_params, dfull, num_boost_round=6000 if not SMALL else 200, valid_sets=[dva],
                        valid_names=["val"], callbacks=[lgb.early_stopping(100, verbose=False),
                                                        lgb.record_evaluation(evals), lgb.log_evaluation(250)])
    del dfull, full
    C.MODELS.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(C.MODELS / "lgbm.txt"), num_iteration=booster.best_iteration)
    gain = pd.Series(booster.feature_importance("gain", iteration=booster.best_iteration), index=FEATS)
    write_json(OUT / "lgbm_params.json", {"params": final_params, "best_iteration": booster.best_iteration,
                                          "val_sample_auc_curve": evals["val"]["auc"][::10]})
    finish("lgbm", lambda df: booster.predict(to_matrix(df, FEATS), num_iteration=booster.best_iteration),
           {"search": search, "best_search_params": {k: best[0][k] for k in space},
            "best_iteration": booster.best_iteration,
            "gain_importance_top25": (gain / gain.sum()).sort_values(ascending=False).head(25).round(5).to_dict()})


if __name__ == "__main__":
    which = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    {"baselines": run_baselines, "logreg": run_logreg, "rf": run_rf, "lgbm": run_lgbm}[which]()
    log("done")
