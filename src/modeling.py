"""Helpers shared by the training and evaluation scripts: data loading, feature matrices, metrics."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
                             roc_auc_score)

import config as C

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def feature_meta() -> dict:
    return json.loads((C.RESULTS / "feature_list.json").read_text())


def feature_columns(groups: list[str] | None = None) -> list[str]:
    fg = feature_meta()["feature_groups"]
    groups = groups or list(fg)
    return [c for g in groups for c in fg[g]]


CATEGORICAL = ["airline", "origin", "dest"]
INFO = ["fid", "FlightDate", "label"]


def load_split(split: str, columns: list[str] | None = None, sample: int | None = None,
               seed: int = C.SEED) -> pd.DataFrame:
    """Read one split; optionally a uniform random sample of `sample` rows."""
    cols = None if columns is None else list(dict.fromkeys(INFO + columns))
    df = pd.read_parquet(C.FEATURES / f"{split}.parquet", columns=cols)
    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=seed)
    return df.reset_index(drop=True)


def category_levels() -> dict[str, list[str]]:
    """Category levels fixed on the training split (unseen levels in later splits become missing)."""
    path = C.RESULTS / "models" / "category_levels.json"
    if path.exists():
        return json.loads(path.read_text())
    df = pd.read_parquet(C.FEATURES / "train.parquet", columns=CATEGORICAL)
    levels = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(levels))
    return levels


def to_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Feature matrix: float32 numerics, pandas categoricals with training-set levels."""
    levels = category_levels()
    X = pd.DataFrame(index=df.index)
    for c in features:
        if c in CATEGORICAL:
            X[c] = pd.Categorical(df[c], categories=levels[c])
        else:
            X[c] = df[c].astype("float32")
    return X


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])])


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6)
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    single_class = len(np.unique(y)) < 2
    return {
        "n": int(len(y)), "late_share": float(y.mean()),
        "roc_auc": float("nan") if single_class else float(roc_auc_score(y, p)),
        "pr_auc": float("nan") if single_class else float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "threshold": float(threshold), "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "accuracy": (tp + tn) / len(y),
    }


def save_predictions(model: str, split: str, df: pd.DataFrame, p: np.ndarray) -> None:
    C.MODELS.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"fid": df["fid"].values, "label": df["label"].values.astype("int8"),
                        "p": np.asarray(p, dtype="float32")})
    out.to_parquet(C.MODELS / f"preds_{model}_{split}.parquet", index=False)


def write_json(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


class Clip(BaseEstimator, TransformerMixin):
    """Clip each column to its 0.5th-99.5th training percentiles (limits the pull of extreme values)."""

    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(X, 0.5, axis=0), np.nanpercentile(X, 99.5, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)
