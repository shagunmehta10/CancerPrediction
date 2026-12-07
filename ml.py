"""
Model training, loading, prediction and explanation for the Breast Cancer demo.

Fixes vs. the original project
------------------------------
* app.py and train_model.py trained the model separately and never shared it; the
  saved .pkl was ignored. Now there is ONE pipeline (StandardScaler + LogisticRegression)
  that is trained once, saved, and reused.
* The sample picker used rows from the whole dataset, including rows the model trained
  on, which made predictions look better than they are. Samples now come only from the
  held-out test split.
* The accuracy shown in the UI was hard-coded (96.49 %). It is now computed.
* Added input validation, "outside training range" warnings, probability-based
  uncertainty, and per-feature explanations.
"""
import hashlib
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data.csv")
DATA_DIR = os.environ.get("APP_DATA_DIR", os.path.join(BASE_DIR, "instance"))
MODEL_PATH = os.path.join(DATA_DIR, "cancer_model.joblib")
os.makedirs(DATA_DIR, exist_ok=True)

SEED = 42
UNCERTAIN_BAND = (0.35, 0.65)  # probabilities in this band are flagged as uncertain

GROUPS = [("mean", "Average of all cells (mean)"),
          ("se", "Variation between cells (standard error)"),
          ("worst", "Most extreme cells (worst)")]
BASE_FEATURES = {
    "radius": "Radius", "texture": "Texture", "perimeter": "Perimeter", "area": "Area",
    "smoothness": "Smoothness", "compactness": "Compactness", "concavity": "Concavity",
    "concave points": "Concave points", "symmetry": "Symmetry", "fractal_dimension": "Fractal dimension",
}
FEATURE_HELP = {
    "radius": "Mean distance from the cell centre to its edge.",
    "texture": "Variation of gray-scale values in the image.",
    "perimeter": "Length of the cell outline.",
    "area": "Size of the cell nucleus.",
    "smoothness": "Local variation in radius lengths.",
    "compactness": "perimeter² / area − 1.",
    "concavity": "Severity of concave portions of the outline.",
    "concave points": "Number of concave portions of the outline.",
    "symmetry": "How symmetric the nucleus is.",
    "fractal_dimension": "Coastline approximation − 1 (how ragged the outline is).",
}


def friendly(feature):
    base, group = feature.rsplit("_", 1)
    label = {"mean": "mean", "se": "variation", "worst": "worst"}[group]
    return f"{BASE_FEATURES[base]} ({label})"


def _data_hash():
    with open(DATA_PATH, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    y = df["diagnosis"].map({"M": 1, "B": 0})
    X = df.drop(columns=[c for c in ("id", "diagnosis") if c in df.columns])
    if y.isna().any() or X.isna().any().any():
        raise ValueError("data.csv contains missing values or unknown diagnosis labels.")
    return X, y


def train():
    X, y = load_dataset()
    idx = np.arange(len(X))
    Xtr, Xte, ytr, yte, _, test_idx = train_test_split(
        X, y, idx, test_size=0.20, random_state=SEED, stratify=y)

    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, random_state=SEED))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    # Plain arrays everywhere so training and prediction see exactly the same input type.
    Xtr_a, Xte_a = Xtr.to_numpy(), Xte.to_numpy()
    cv_acc = cross_val_score(pipe, Xtr_a, ytr, cv=cv, scoring="accuracy")
    pipe.fit(Xtr_a, ytr)

    pred = pipe.predict(Xte_a)
    proba = pipe.predict_proba(Xte_a)[:, 1]
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    metrics = {
        "accuracy": float(accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred)),
        "recall": float(recall_score(yte, pred)),       # sensitivity for malignant
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(yte, pred)),
        "roc_auc": float(roc_auc_score(yte, proba)),
        "cv_accuracy_mean": float(cv_acc.mean()),
        "cv_accuracy_std": float(cv_acc.std()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "n_malignant_test": int(yte.sum()),
    }
    bundle = {
        "pipeline": pipe,
        "features": list(X.columns),
        "metrics": metrics,
        "test_idx": [int(i) for i in test_idx],
        "test_labels": [int(v) for v in yte.values],
        "ranges": {c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in X.columns},
        "means": {c: float(Xtr[c].mean()) for c in X.columns},
        "sklearn_version": sklearn.__version__,
        "data_hash": _data_hash(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def load_or_train():
    """Reuse the saved model unless data.csv or scikit-learn changed."""
    try:
        bundle = joblib.load(MODEL_PATH)
        if bundle.get("sklearn_version") == sklearn.__version__ and bundle.get("data_hash") == _data_hash():
            return bundle
    except Exception:
        pass
    return train()


class Model:
    def __init__(self):
        self.b = load_or_train()
        self.X, self.y = load_dataset()
        self.features = self.b["features"]

    # ---- samples (held-out test rows only) ------------------------------
    @property
    def n_samples(self):
        return len(self.b["test_idx"])

    def sample(self, i):
        row = self.X.iloc[self.b["test_idx"][i]]
        return {f: float(row[f]) for f in self.features}

    def sample_truth(self, i):
        return "Malignant" if self.b["test_labels"][i] == 1 else "Benign"

    # ---- prediction ------------------------------------------------------
    def validate(self, raw):
        """Return (vector, warnings). Raises ValueError for unusable input."""
        if not isinstance(raw, dict):
            raise ValueError("Send the 30 features as a JSON object.")
        problems, values = [], []
        for f in self.features:
            v = raw.get(f)
            try:
                v = float(v)
            except (TypeError, ValueError):
                problems.append(f"{friendly(f)} is missing or not a number")
                continue
            if not np.isfinite(v) or v < 0:
                problems.append(f"{friendly(f)} must be a number ≥ 0")
            values.append(v)
        if problems:
            raise ValueError("; ".join(problems[:6]) + (f" (+{len(problems) - 6} more)" if len(problems) > 6 else ""))
        warnings = []
        for f, v in zip(self.features, values):
            lo, hi = self.b["ranges"][f]
            pad = 0.25 * (hi - lo)
            if v < lo - pad or v > hi + pad:
                warnings.append(f"{friendly(f)} = {v:g} is far outside the range the model saw in training ({lo:g}–{hi:g}).")
        return np.array(values, dtype=float).reshape(1, -1), warnings

    def predict(self, raw):
        x, warnings = self.validate(raw)
        pipe = self.b["pipeline"]
        p_mal = float(pipe.predict_proba(x)[0, 1])
        label = "Malignant" if p_mal >= 0.5 else "Benign"
        lo, hi = UNCERTAIN_BAND
        return {
            "prediction": label,
            "p_malignant": round(p_mal, 4),
            "p_benign": round(1 - p_mal, 4),
            "uncertain": bool(lo <= p_mal <= hi),
            "warnings": warnings,
            "drivers": self._drivers(x),
        }

    def _drivers(self, x, top=5):
        """Exact per-feature contribution to the log-odds of malignancy (logistic regression)."""
        scaler, clf = self.b["pipeline"].named_steps["scaler"], self.b["pipeline"].named_steps["clf"]
        contrib = ((x - scaler.mean_) / scaler.scale_ * clf.coef_)[0]
        order = np.argsort(-np.abs(contrib))[:top]
        return [{"feature": self.features[i], "label": friendly(self.features[i]),
                 "value": float(x[0, i]), "contribution": round(float(contrib[i]), 3),
                 "direction": "malignant" if contrib[i] > 0 else "benign"} for i in order]

    def info(self):
        m = self.b["metrics"]
        return {"metrics": m, "n_features": len(self.features), "trained_at": self.b["trained_at"],
                "sklearn_version": self.b["sklearn_version"], "n_samples_total": int(len(self.X)),
                "uncertain_band": list(UNCERTAIN_BAND)}


if __name__ == "__main__":
    b = train()
    print(json.dumps(b["metrics"], indent=2))
