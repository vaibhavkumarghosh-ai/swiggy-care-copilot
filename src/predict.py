"""Part B/F: load models and score single orders (real-time) or whole files (batch)."""
import os

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENTER_PATH, assign_segment

# Cheapest threshold from the cost table in docs/modelling_report.md (train.py checks this value).
RISK_THRESHOLD = 0.2

MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
_NON_FEATURES = ["order_id", "customer_id", "order_date", "distance_band", "refund_requested"]


_MODEL_CACHE = {}


def load_model(version="v2"):
    """Load model_v1.pkl or model_v2.pkl (a fitted scikit-learn / XGBoost estimator or pipeline); loaded once, then cached."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    if version not in _MODEL_CACHE:
        _MODEL_CACHE[version] = joblib.load(MODEL_FILES[version])
    return _MODEL_CACHE[version]


def model_matrix(df_features):
    """Add segment one-hot columns to a feature table (needs customer_id) and drop non-feature columns."""
    n_seg = joblib.load(SEGMENTER_PATH)["kmeans"].n_clusters
    seg_cols = ["customer_id", "orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
    segs = [assign_segment(r["customer_id"], r) for r in df_features[seg_cols].to_dict("records")]
    X = df_features.drop(columns=[c for c in _NON_FEATURES if c in df_features.columns]).copy()
    for s in range(n_seg):
        X[f"segment_{s}"] = (np.array(segs) == s).astype(int)
    return X


def _score(df_clean, model):
    X = model_matrix(build_features(df_clean))
    X = X.reindex(columns=list(model.feature_names_in_), fill_value=0)
    return model.predict_proba(X)[:, 1]


def predict_one(order_dict, model=None):
    """Refund-risk probability for ONE cleaned order (dict of every column except refund_requested)."""
    model = model or load_model("v2")
    return float(_score(pd.DataFrame([order_dict]), model)[0])


def predict_batch(input_csv, output_csv, model=None):
    """Score a whole CSV of cleaned orders; write order_id, risk_probability, risk_flag; return the DataFrame."""
    model = model or load_model("v2")
    df = pd.read_csv(input_csv)
    p = _score(df, model)
    out = pd.DataFrame({"order_id": df["order_id"], "risk_probability": p,
                        "risk_flag": (p >= RISK_THRESHOLD).astype(int)})
    out.to_csv(output_csv, index=False)
    return out
