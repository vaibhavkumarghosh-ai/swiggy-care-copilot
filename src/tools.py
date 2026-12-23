"""Part E: the four agent tools. Plain functions with docstrings; each returns a dictionary and never raises for bad IDs."""
import re

import pandas as pd

from src import rag
from src.predict import RISK_THRESHOLD, load_model, predict_one

ORDERS_PATH = "data/processed/orders_clean.csv"
ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
_CACHE = {}


def _orders():
    if "df" not in _CACHE:
        _CACHE["df"] = pd.read_csv(ORDERS_PATH).set_index("order_id", drop=False)
    return _CACHE["df"]


def _lookup(order_id):
    """(row as dict, None) or (None, error dict). Shared by the order tools so one tool call = one lookup."""
    oid = str(order_id).strip()
    if not ORDER_ID_PATTERN.match(oid):
        return None, {"error": f"Malformed order ID '{order_id}': it must be ORD followed by exactly six digits."}
    df = _orders()
    if oid not in df.index:
        return None, {"error": f"Order {oid} was not found."}
    return df.loc[oid].to_dict(), None


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr and
    membership_level, or {"error": ...} when the ID is malformed (must be ORD + 6 digits) or not found.
    """
    row, err = _lookup(order_id)
    if err:
        return err
    return {"order_id": row["order_id"], "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": float(row["order_value_inr"]), "membership_level": row["membership_level"]}


def compensation_for_delay(delay_min):
    """Policy P01 exactly: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0."""
    return 100 if delay_min >= 60 else 50 if delay_min >= 30 else 0


def check_delay_compensation(order_id):
    """Apply policy P01 to an order. Returns order_id, delay_min, compensation_inr and policy_id ("P01"), or {"error": ...}."""
    row, err = _lookup(order_id)
    if err:
        return err
    delay = int(row["actual_delivery_min"] - row["promised_eta_min"])
    return {"order_id": row["order_id"], "delay_min": delay, "compensation_inr": compensation_for_delay(delay), "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Refund-risk probability of an order from models/model_v2.pkl (features built with the Part A code).

    Returns order_id, risk_probability, risk_threshold and high_risk (True when probability >= RISK_THRESHOLD), or {"error": ...}.
    """
    row, err = _lookup(order_id)
    if err:
        return err
    order = {k: v for k, v in row.items() if k not in ("refund_requested", "is_high_value_order")}
    p = predict_one(order, load_model("v2"))
    return {"order_id": row["order_id"], "risk_probability": round(p, 4), "risk_threshold": RISK_THRESHOLD, "high_risk": bool(p >= RISK_THRESHOLD)}


def search_policy(query):
    """Part D retrieval: the top-3 policy chunks for the query as {query, results: [{chunk_id, text, score}]}."""
    if not str(query).strip():
        return {"error": "The query is empty."}
    return {"query": query, "results": rag.retrieve(query, k=3)}


TOOLS = {"get_order_details": get_order_details, "check_delay_compensation": check_delay_compensation,
         "predict_refund_risk": predict_refund_risk, "search_policy": search_policy}
