"""Part B task 1: customer segmentation with K-Means."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
SEGMENTS_CSV = os.path.join("data", "processed", "customer_segments.csv")


def build_customer_table(orders_features):
    """One row per customer_id with the three segmentation columns (constant per customer)."""
    return orders_features.groupby("customer_id")[SEG_COLS].first()


def k_sweep(cust, k_range=range(2, 7)):
    """Inertia and silhouette score of K-Means for every K (standardised columns, random_state=42)."""
    X = StandardScaler().fit_transform(cust[SEG_COLS])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile):
    """Short business names from the profile (works for any K; falls back to 'Segment i')."""
    names = {s: f"Segment {s}" for s in profile.index}
    freq = profile["orders_last_90d"].idxmax()
    newbie = profile["customer_tenure_days"].idxmin()
    names[freq] = "Frequent loyalists"
    names[newbie] = "New / occasional"
    rest = [s for s in profile.index if s not in (freq, newbie)]
    if rest:
        big = profile.loc[rest, "avg_order_value_inr"].idxmax()
        names[big] = "Big-basket regulars"
    return names


def fit_segments(orders_features, k):
    """Fit scaler + K-Means, save artefacts, return (orders_with_segment, profile, customer_segments)."""
    cust = build_customer_table(orders_features)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaler.transform(cust[SEG_COLS]))
    cust_seg = pd.DataFrame({"customer_id": cust.index, "segment": km.labels_})

    orders = orders_features.merge(cust_seg, on="customer_id", how="left")
    prof = cust.assign(segment=km.labels_).groupby("segment").agg(
        n_customers=("orders_last_90d", "size"),
        orders_last_90d=("orders_last_90d", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean"))
    prof["refund_rate_pct"] = orders.groupby("segment")["refund_requested"].mean() * 100
    prof["n_orders"] = orders.groupby("segment").size()
    names = name_segments(prof)
    prof.insert(0, "name", pd.Series(names))

    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS, "names": names}, SEGMENTER_PATH)
    cust_seg.to_csv(SEGMENTS_CSV, index=False)
    orders.to_csv(os.path.join("data", "processed", "orders_model.csv"), index=False)
    return orders, prof, cust_seg


def assign_segment(customer_id=None, row=None, _cache={}):
    """Segment of a customer: lookup in customer_segments.csv; for unseen customers use the saved K-Means."""
    if "map" not in _cache:
        m = pd.read_csv(SEGMENTS_CSV)
        _cache["map"] = dict(zip(m.customer_id, m.segment))
    if customer_id in _cache["map"]:
        return int(_cache["map"][customer_id])
    seg = joblib.load(SEGMENTER_PATH)
    x = pd.DataFrame([row])[seg["columns"]]
    return int(seg["kmeans"].predict(seg["scaler"].transform(x))[0])
