"""Part A: feature engineering. No scaling here (scaling is done inside modelling, Part B)."""
import numpy as np
import pandas as pd

from src.data import load_fill_values, parse_dates

# Fixed category lists so that a single order (predict_one) gets the same columns as the full table.
CITY_TIERS = ["Metro", "Tier-2"]
CUISINES = ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
PAYMENT_MODES = ["UPI", "Card", "Cash on Delivery", "Wallet"]
WEATHERS = ["Clear", "Rain"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Manual distance bins (km): covers the full range 0.4 - 14 (and anything beyond).
DISTANCE_EDGES = [0, 2, 4, 6, 8, np.inf]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-8km", "8km+"]

ONEHOT_COLUMNS = (
    [f"city_tier_{v}" for v in CITY_TIERS]
    + [f"cuisine_category_{v}" for v in CUISINES]
    + [f"payment_mode_{v}" for v in PAYMENT_MODES]
    + [f"weather_{v}" for v in WEATHERS]
)


def build_features(df):
    """Take cleaned orders and return a feature table (columns listed in the brief)."""
    d = df.copy()
    # accept raw text dates too (single order from the API)
    d["order_date"] = parse_dates(d["order_date"])
    fills = load_fill_values()
    for c in ["restaurant_rating", "customer_age"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(fills[c])   # None / NaN from an API request -> training median

    # date-time features
    d["order_month"] = d["order_date"].dt.month
    d["order_dayofweek"] = d["order_date"].dt.dayofweek
    d["is_weekend"] = (d["order_dayofweek"] >= 5).astype(int)
    # derived features
    d["delay_min"] = d["actual_delivery_min"] - d["promised_eta_min"]
    d["delay_ratio"] = d["delay_min"] / d["promised_eta_min"]
    d["value_per_item"] = d["order_value_inr"] / d["items_count"]
    # binned feature
    d["distance_band"] = pd.cut(d["delivery_distance_km"], bins=DISTANCE_EDGES,
                                labels=DISTANCE_LABELS, include_lowest=True).astype(str)
    # ordinal encoding Basic < Silver < Gold
    d["membership_level_code"] = d["membership_level"].map(MEMBERSHIP_ORDER)
    # one-hot with fixed categories
    for col, cats in [("city_tier", CITY_TIERS), ("cuisine_category", CUISINES),
                      ("payment_mode", PAYMENT_MODES), ("weather", WEATHERS)]:
        for v in cats:
            d[f"{col}_{v}"] = (d[col] == v).astype(int)

    keep = ["order_id", "customer_id", "order_date", "order_hour", "items_count", "order_value_inr",
            "delivery_distance_km", "promised_eta_min", "actual_delivery_min", "restaurant_rating",
            "customer_age", "customer_tenure_days", "orders_last_90d", "avg_order_value_inr",
            "order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
            "value_per_item", "distance_band", "membership_level_code"] + ONEHOT_COLUMNS
    if "refund_requested" in d.columns:
        keep.append("refund_requested")
    return d[keep].reset_index(drop=True)
