"""Acceptance checks for Part F (in-process TestClient; works with the real encoder or CARE_ENCODER=standin)."""
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app as A
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one

c = TestClient(A.app)
assert c.get("/health").json()["status"] == "ok"
o = pd.read_csv("data/processed/orders_clean.csv")
row = o[o.order_id == "ORD000266"].iloc[0].drop(["refund_requested", "is_high_value_order", "city"]).to_dict()
row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
r = c.post("/predict-risk", json=row)
assert r.status_code == 200 and set(r.json()) >= {"risk_probability", "high_risk", "risk_threshold", "model_version"} and 0 <= r.json()["risk_probability"] <= 1
assert r.json()["high_risk"] == (r.json()["risk_probability"] >= RISK_THRESHOLD)
for bad in [dict(row, items_count=0), dict(row, payment_mode="Bitcoin"), dict(row, order_date="31/02/2026"), dict(row, surprise=1),
            {k: v for k, v in row.items() if k != "customer_id"}, dict(row, order_hour=25)]:
    assert c.post("/predict-risk", json=bad).status_code == 422
assert c.post("/predict-risk", json=dict(row, restaurant_rating=None, customer_age=None)).status_code == 200
assert c.post("/predict-risk", content=b"not json", headers={"Content-Type": "application/json"}).status_code == 422
print("/predict-risk: valid accepted, 7 kinds of invalid payload rejected with 422")

t = c.post("/triage", json={"text": "My food has not arrived and it is very late"})
assert t.status_code == 200 and t.json()["category"] == "late_delivery" and 0 < t.json()["confidence"] <= 1
assert c.post("/triage", json={"text": "   "}).status_code == 422 and c.post("/triage", json={}).status_code == 422
print("/triage OK")

a1 = c.post("/ask", json={"message": "My order ORD000266 was very late.", "session_id": "t-1"})
a2 = c.post("/ask", json={"message": "Will I get any compensation for it?", "session_id": "t-1"})
a3 = c.post("/ask", json={"message": "Will I get any compensation for it?", "session_id": "t-2"})
assert a1.status_code == a2.status_code == a3.status_code == 200
assert "104" in a2.json()["answer"] and "ORD000266" in a2.json()["answer"]           # session t-1 remembers the order
assert a3.json()["tools_called"] != ["get_order_details", "check_delay_compensation"]  # session t-2 has no memory of it
for bad in [{"message": "hi"}, {"session_id": "x"}, {"message": "", "session_id": "x"}, {"message": "hi", "session_id": "bad id!"}]:
    assert c.post("/ask", json=bad).status_code == 422
print("/ask: sessions are isolated, invalid payloads rejected")

model = load_model("v2")
s = o.sample(20, random_state=3)
s.to_csv("data/processed/_t20.csv", index=False)
b = predict_batch("data/processed/_t20.csv", "data/processed/_t20_out.csv", model)
one = np.array([predict_one({k: v for k, v in r_.items() if k not in ("refund_requested", "is_high_value_order")}, model) for r_ in s.to_dict("records")])
assert np.abs(b.risk_probability.to_numpy() - one).max() < 1e-9
import os
for f in ("_t20.csv", "_t20_out.csv"):
    os.remove("data/processed/" + f)
print("predict_batch == predict_one for 20 orders")
print("Part F checks passed")
