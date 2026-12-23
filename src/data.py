"""Part A: reading, auditing and cleaning the raw order and ticket data."""
import json
import os

import numpy as np
import pandas as pd

DATE_FORMAT = "%d-%m-%Y"
CLEAN_PARAMS_PATH = os.path.join("data", "processed", "clean_params.json")
# Fallback fill values (used if clean_params.json has not been written yet).
DEFAULT_FILL = {"restaurant_rating": 4.1, "customer_age": 41.0}


def read_orders(path):
    """Read the raw orders CSV into a DataFrame (order_date stays as text)."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return shape, dtypes, missing counts, duplicate count and describe() of the orders."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def parse_dates(s):
    """Parse order dates: explicit DD-MM-YYYY for raw text; ISO only for already-saved files."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    try:
        return pd.to_datetime(s, format=DATE_FORMAT)
    except (ValueError, TypeError):
        return pd.to_datetime(s, format="%Y-%m-%d")


def iqr_fences(s):
    """Return (lower, upper) fences using the 1.5 x IQR rule."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def load_fill_values():
    """Fill values learned in clean_orders (median rating and median age)."""
    if os.path.exists(CLEAN_PARAMS_PATH):
        with open(CLEAN_PARAMS_PATH) as f:
            return json.load(f)["fill_values"]
    return dict(DEFAULT_FILL)


def clean_orders(df, save_path=None):
    """Clean the raw orders.

    - drop exact duplicate rows (keep first)
    - parse order_date with the explicit format DD-MM-YYYY
    - fill missing restaurant_rating and customer_age with their MEDIANS
    - add is_high_value_order (IQR outlier flag on order_value_inr); nothing is deleted
    """
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = parse_dates(out["order_date"])

    fills = {c: float(out[c].median()) for c in ["restaurant_rating", "customer_age"]}
    for c, v in fills.items():
        out[c] = out[c].fillna(v)

    lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    out = out.reset_index(drop=True)

    os.makedirs(os.path.dirname(CLEAN_PARAMS_PATH), exist_ok=True)
    with open(CLEAN_PARAMS_PATH, "w") as f:
        json.dump({"fill_values": fills, "order_value_fences": [float(lo), float(hi)]}, f, indent=2)
    if save_path:
        out.to_csv(save_path, index=False)
    return out
