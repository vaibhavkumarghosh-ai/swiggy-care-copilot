"""Part F: starts the API on localhost, sends real requests, times predict_one / predict_batch and writes docs/api_log.md.

Run from the repo root:   python -m src.make_api_log
(The /ask requests need the MiniLM model; with the offline stand-in encoder that section is marked pending.)
"""
import json
import os
import platform
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request

import joblib
import numpy as np
import pandas as pd

from src import text as T
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.reporting import md, update_results, write

PORT = 8000
BASE = f"http://127.0.0.1:{PORT}"
START_CMD = f"uvicorn app:app --host 127.0.0.1 --port {PORT}"


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status, text = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode()
    ms = (time.perf_counter() - t) * 1000
    return status, json.loads(text), ms


def block(title, method, path, body, status, resp, ms):
    return (f"**{title}**\n\nRequest: `{method} {path}`\n```json\n{json.dumps(body, indent=2) if body is not None else '(no body)'}\n```\n"
            f"Response: HTTP {status}, **{ms:.1f} ms**\n```json\n{json.dumps(resp, indent=2)}\n```\n")


def order_payload(df, oid, **changes):
    row = df[df.order_id == oid].iloc[0].drop(["refund_requested", "is_high_value_order", "city"]).to_dict()
    row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
    row.update(changes)
    return row


def main():
    orders = pd.read_csv("data/processed/orders_clean.csv")
    R = ["# API Log (Part F)\n",
         f"Environment: Python {platform.python_version()}, {os.cpu_count()} CPU core(s), {platform.system()}. All times are wall-clock milliseconds measured by the client on localhost.\n",
         f"**Start command (from the repository root):**\n```\n{START_CMD}\n```\n"]
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                call("GET", "/health")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not start")
        st, h, ms = call("GET", "/health")
        R.append("## GET /health\n")
        R.append(block("Health check", "GET", "/health", None, st, h, ms))

        # ---------------- /predict-risk
        R.append("## POST /predict-risk\n")
        good1 = order_payload(orders, "ORD000266")
        good2 = order_payload(orders, "ORD000001", restaurant_rating=None, customer_age=None)
        bad = order_payload(orders, "ORD000002", items_count=0, payment_mode="Bitcoin")
        for title, body in [("1. Valid order ORD000266 (a 104-minute delay)", good1), ("2. Valid order ORD000001 with the optional rating and age left empty (filled with training medians)", good2),
                            ("3. INVALID: items_count = 0 and an unknown payment mode (rejected)", bad)]:
            R.append(block(title, "POST", "/predict-risk", body, *call("POST", "/predict-risk", body)))

        # ---------------- /triage
        R.append("## POST /triage\n")
        for title, body in [("1. Late delivery text", {"text": "My food has not arrived and it is very late, ORDER #ORD000266"}),
                            ("2. Payment text", {"text": "Money was deducted from my card but the order failed"}),
                            ("3. App text", {"text": "The app keeps crashing when I open the cart"}),
                            ("4. INVALID: blank text (rejected)", {"text": "   "})]:
            R.append(block(title, "POST", "/triage", body, *call("POST", "/triage", body)))

        # ---------------- /ask
        R.append("## POST /ask\n")
        if T.using_standin():
            R.append("> **PENDING: the /ask requests were not logged.** The agent's memory and policy search need the real all-MiniLM-L6-v2 encoder, which this build environment could not load. "
                     "Run `python -m src.make_api_log` on a machine with the model and this section is filled in automatically (the endpoint itself was exercised with the offline stand-in and rejects invalid payloads).\n")
            for body in [{"message": "hi"}]:
                assert call("POST", "/ask", body)[0] == 422
        else:
            sid = "demo-session-1"
            for title, msg in [("1. Introduction (starts the session's memory)", "Hi, I am Aarav from Pune."),
                               ("2. Order with an ID (tools: get_order_details, check_delay_compensation)", "My order ORD000266 was very late."),
                               ("3. No ID in the message: the order comes from the session memory", "Will I get any compensation for it?")]:
                body = {"message": msg, "session_id": sid}
                R.append(block(title, "POST", "/ask", body, *call("POST", "/ask", body)))
            bad = {"message": "Will I get any compensation for it?"}
            R.append(block("4. INVALID: session_id missing (rejected)", "POST", "/ask", bad, *call("POST", "/ask", bad)))

        # ---------------- batch versus real time
        sample = orders.sample(100, random_state=42)
        rows = [{k: v for k, v in r.items() if k not in ("refund_requested", "is_high_value_order")} for r in sample.to_dict("records")]
        t = time.perf_counter(); joblib.load("models/model_v2.pkl"); load_ms = (time.perf_counter() - t) * 1000
        model = load_model("v2")
        predict_one(rows[0], model)                                   # warm-up (not timed)
        t = time.perf_counter()
        ones = [predict_one(r, model) for r in rows]
        one_ms = (time.perf_counter() - t) * 1000 / len(rows)
        t = time.perf_counter()
        out = predict_batch("data/processed/orders_clean.csv", "data/processed/_batch_out.csv", model)
        batch_ms = (time.perf_counter() - t) * 1000
        os.remove("data/processed/_batch_out.csv")
        s20 = orders.sample(20, random_state=7)
        s20.to_csv("data/processed/_s20.csv", index=False)
        b20 = predict_batch("data/processed/_s20.csv", "data/processed/_s20_out.csv", model)
        o20 = np.array([predict_one({k: v for k, v in r.items() if k not in ("refund_requested", "is_high_value_order")}, model) for r in s20.to_dict("records")])
        diff = float(np.abs(b20.risk_probability.to_numpy() - o20).max())
        for f in ("_s20.csv", "_s20_out.csv"):
            os.remove("data/processed/" + f)
        n = len(orders)
        tab = pd.DataFrame([{"mode": "predict_one (100 calls, model already loaded)", "orders scored": 100, "total ms": one_ms * 100, "ms per order": one_ms},
                            {"mode": "predict_batch (one call, all orders, includes reading and writing the CSV)", "orders scored": n, "total ms": batch_ms, "ms per order": batch_ms / n}])
        R.append("## Batch versus real-time prediction\n")
        R.append(f"`predict_one` was called 100 times on 100 random orders (`random_state=42`) after one untimed warm-up call; `predict_batch` was called once on `orders_clean.csv` ({n} orders). "
                 f"Loading `model_v2.pkl` from disk takes {load_ms:.1f} ms once per process (the service loads it once and caches it).\n")
        R.append(md(tab, index=False, int_cols=["orders scored"], floatfmt=".3f") + "\n")
        R.append(f"Average time of one `predict_one` call: **{one_ms:.3f} ms**. Total time of `predict_batch` over all {n} orders: **{batch_ms:.1f} ms**. "
                 f"Batch is about {one_ms / (batch_ms / n):.0f} times cheaper per order than single calls.\n")
        R.append(f"Agreement check: for 20 random orders, the in-memory probabilities returned by `predict_batch` and by `predict_one` differ by at most **{diff:.2e}** (required: within 1e-9). "
                 f"`predict_batch` flagged {int(out.risk_flag.sum())} of {n} orders at RISK_THRESHOLD = {RISK_THRESHOLD}.\n")
        R.append("**Which mode for which use case**\n")
        R += ["- **Batch:** a nightly list of yesterday's delivered orders ranked by refund risk, so care can check high-risk ones proactively (P12 review) before the customer complains; speed per order matters, latency does not.",
              "- **Batch:** weekly monitoring and retraining checks (score distribution, refund rate by segment), which need the whole table at once.",
              "- **Real-time (`predict_one` / `/predict-risk`):** a live chat or a care agent screen that needs a risk flag for the order the customer is talking about right now, within a fraction of a second.",
              "- **Real-time (`/triage`, `/ask`):** every incoming message must be classified and answered while the customer waits; there is no batch of tickets to wait for.",
              "- Reason: batch amortises feature building and model calls over thousands of rows, while real-time pays the per-call overhead but gives an answer inside the conversation.\n"]
        update_results("api", {"predict_one_ms": round(one_ms, 3), "predict_batch_total_ms": round(batch_ms, 1), "batch_ms_per_order": round(batch_ms / n, 4),
                               "agreement_max_diff": diff}, always=True)
    finally:
        server.terminate()
        server.wait(timeout=10)
    write("docs/api_log.md", "\n".join(R))
    return {"predict_one_ms": one_ms, "batch_ms": batch_ms, "diff": diff}


if __name__ == "__main__":
    print(main())
