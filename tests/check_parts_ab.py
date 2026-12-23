"""Acceptance checks for Parts A and B. Run from repo root: python -m tests.check_parts_ab"""
import time

import numpy as np
import pandas as pd

from src.data import audit_orders, clean_orders, read_orders
from src.features import build_features
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one

raw = read_orders("data/raw/orders.csv")
a = audit_orders(raw)
assert a["shape"] == (4080, 21) and a["n_duplicates"] == 80
assert a["missing"]["restaurant_rating"] == 169 and a["missing"]["customer_age"] == 195
c = clean_orders(raw)
assert len(c) == 4000 and c.isna().sum().sum() == 0 and c.order_id.is_unique
f = build_features(c)
assert f.distance_band.notna().all()
assert f.groupby("membership_level_code").size().index.tolist() == [0, 1, 2]
m = c.set_index("order_id").membership_level.map({"Basic": 0, "Silver": 1, "Gold": 2})
assert (f.set_index("order_id").membership_level_code == m).all()
print("Part A checks passed")

assert load_model("v1") is not None and load_model("v2") is not None
clean_csv = pd.read_csv("data/processed/orders_clean.csv")
sample = clean_csv.sample(20, random_state=1)
sample.to_csv("data/processed/_sample20.csv", index=False)
batch = predict_batch("data/processed/_sample20.csv", "data/processed/_sample20_out.csv")
one = np.array([predict_one({k: v for k, v in r.items() if k != "refund_requested"}) for r in sample.to_dict("records")])
assert np.abs(one - batch.risk_probability.to_numpy()).max() < 1e-9
print("predict_one == predict_batch (max diff %.2e)" % np.abs(one - batch.risk_probability.to_numpy()).max())

# a raw-format date string (DD-MM-YYYY) as the API would send it
r = {k: v for k, v in sample.iloc[0].items() if k != "refund_requested"}
r["order_date"] = pd.to_datetime(r["order_date"]).strftime("%d-%m-%Y")
assert abs(predict_one(r) - one[0]) < 1e-9
# a brand-new customer (not in customer_segments.csv) still gets a segment
r["customer_id"] = "C9999"
print("unseen customer prob:", round(predict_one(r), 4), "| RISK_THRESHOLD =", RISK_THRESHOLD)

t = time.time(); full = predict_batch("data/processed/orders_clean.csv", "data/processed/_all_out.csv"); tb = time.time() - t
print(f"batch of {len(full)}: {tb:.2f}s total, flagged {int(full.risk_flag.sum())}")
import os
for p in ["_sample20.csv", "_sample20_out.csv", "_all_out.csv", "_report_ctx.pkl"]:
    os.path.exists("data/processed/" + p) and os.remove("data/processed/" + p)
print("Part B checks passed")
