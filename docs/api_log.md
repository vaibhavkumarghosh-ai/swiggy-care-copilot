# API Log (Part F)

Environment: Python 3.13.14, 12 CPU core(s), Windows. All times are wall-clock milliseconds measured by the client on localhost.

**Start command (from the repository root):**
```
uvicorn app:app --host 127.0.0.1 --port 8000
```

## GET /health

**Health check**

Request: `GET /health`
```json
(no body)
```
Response: HTTP 200, **7.3 ms**
```json
{
  "status": "ok",
  "model_version": "v2",
  "model_type": "XGBClassifier",
  "risk_threshold": 0.2,
  "ticket_classifier": "tfidf",
  "open_sessions": 0
}
```

## POST /predict-risk

**1. Valid order ORD000266 (a 104-minute delay)**

Request: `POST /predict-risk`
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338
}
```
Response: HTTP 200, **131.6 ms**
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.805874,
  "risk_threshold": 0.2,
  "high_risk": true,
  "model_version": "v2"
}
```

**2. Valid order ORD000001 with the optional rating and age left empty (filled with training medians)**

Request: `POST /predict-risk`
```json
{
  "order_id": "ORD000001",
  "customer_id": "C0304",
  "order_date": "2026-02-15",
  "order_hour": 21,
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 334,
  "delivery_distance_km": 2.4,
  "promised_eta_min": 31,
  "actual_delivery_min": 60,
  "restaurant_rating": null,
  "customer_age": null,
  "customer_tenure_days": 978,
  "orders_last_90d": 18,
  "avg_order_value_inr": 283
}
```
Response: HTTP 200, **50.6 ms**
```json
{
  "order_id": "ORD000001",
  "risk_probability": 0.109526,
  "risk_threshold": 0.2,
  "high_risk": false,
  "model_version": "v2"
}
```

**3. INVALID: items_count = 0 and an unknown payment mode (rejected)**

Request: `POST /predict-risk`
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "Bitcoin",
  "weather": "Rain",
  "items_count": 0,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811
}
```
Response: HTTP 422, **4.7 ms**
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'",
      "input": "Bitcoin",
      "ctx": {
        "expected": "'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
      }
    },
    {
      "type": "greater_than_equal",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than or equal to 1",
      "input": 0,
      "ctx": {
        "ge": 1
      }
    }
  ]
}
```

## POST /triage

**1. Late delivery text**

Request: `POST /triage`
```json
{
  "text": "My food has not arrived and it is very late, ORDER #ORD000266"
}
```
Response: HTTP 200, **69.5 ms**
```json
{
  "category": "late_delivery",
  "confidence": 0.487065
}
```

**2. Payment text**

Request: `POST /triage`
```json
{
  "text": "Money was deducted from my card but the order failed"
}
```
Response: HTTP 200, **7.9 ms**
```json
{
  "category": "payment_failure",
  "confidence": 0.753618
}
```

**3. App text**

Request: `POST /triage`
```json
{
  "text": "The app keeps crashing when I open the cart"
}
```
Response: HTTP 200, **18.4 ms**
```json
{
  "category": "app_or_account",
  "confidence": 0.877969
}
```

**4. INVALID: blank text (rejected)**

Request: `POST /triage`
```json
{
  "text": "   "
}
```
Response: HTTP 422, **13.5 ms**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be blank",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## POST /ask

**1. Introduction (starts the session's memory)**

Request: `POST /ask`
```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo-session-1"
}
```
Response: HTTP 200, **15859.7 ms**
```json
{
  "session_id": "demo-session-1",
  "answer": "Hello Aarav from Pune, nice to meet you. How can I help you today? Send your order ID if it is about an order. [MEMORY]",
  "trace": [
    {
      "thought": "R5: this is a greeting or introduction, so no tool is needed; I greet using the key facts.",
      "action": "greet",
      "action_input": {
        "facts": {
          "name": "Aarav",
          "city": "Pune"
        }
      },
      "observation": "greeting prepared"
    },
    {
      "thought": "Observe: the tool results and memory are in the Context; the mock LLM answers from the first chunk only.",
      "action": "mock_llm",
      "action_input": {
        "context_tags": [
          "MEMORY"
        ],
        "sufficient": true
      },
      "observation": "Hello Aarav from Pune, nice to meet you. How can I help you today? Send your order ID if it is about an order. [MEMORY]"
    }
  ],
  "route": "R5",
  "tools_called": [],
  "memory": {
    "buffer_view_tokens": 0,
    "dropped_from_view": false,
    "recalled": [],
    "facts": {
      "name": "Aarav",
      "city": "Pune"
    }
  }
}
```

**2. Order with an ID (tools: get_order_details, check_delay_compensation)**

Request: `POST /ask`
```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo-session-1"
}
```
Response: HTTP 200, **104.2 ms**
```json
{
  "session_id": "demo-session-1",
  "answer": "Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134), so under policy P01 you receive an INR 100 wallet credit, added automatically within 24 hours. [P01]",
  "trace": [
    {
      "thought": "R2: the message has the well-formed order ID ORD000266; I look up the order first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "The order exists; policy P01 decides the compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Observe: the tool results and memory are in the Context; the mock LLM answers from the first chunk only.",
      "action": "mock_llm",
      "action_input": {
        "context_tags": [
          "P01",
          "TOOL"
        ],
        "sufficient": true
      },
      "observation": "Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134), so under policy P01 you receive an INR 100 wallet credit, added automatically within 24 hours. [P01]"
    }
  ],
  "route": "R2",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation"
  ],
  "memory": {
    "buffer_view_tokens": 31,
    "dropped_from_view": false,
    "recalled": [
      {
        "turn": 1,
        "text": "Hi, I am Aarav from Pune.",
        "score": 0.16036720139119276
      }
    ],
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    }
  }
}
```

**3. No ID in the message: the order comes from the session memory**

Request: `POST /ask`
```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo-session-1"
}
```
Response: HTTP 200, **55.0 ms**
```json
{
  "session_id": "demo-session-1",
  "answer": "Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134), so under policy P01 you receive an INR 100 wallet credit, added automatically within 24 hours. [P01]",
  "trace": [
    {
      "thought": "R3: no ID in the message, but the customer is talking about lateness/compensation and I remember order ORD000266; I look up the order first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "The order exists; policy P01 decides the compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Observe: the tool results and memory are in the Context; the mock LLM answers from the first chunk only.",
      "action": "mock_llm",
      "action_input": {
        "context_tags": [
          "P01",
          "TOOL"
        ],
        "sufficient": true
      },
      "observation": "Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134), so under policy P01 you receive an INR 100 wallet credit, added automatically within 24 hours. [P01]"
    }
  ],
  "route": "R3",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation"
  ],
  "memory": {
    "buffer_view_tokens": 67,
    "dropped_from_view": false,
    "recalled": [
      {
        "turn": 2,
        "text": "My order ORD000266 was very late.",
        "score": 0.09202561366630407
      },
      {
        "turn": 1,
        "text": "Hi, I am Aarav from Pune.",
        "score": 0.07346529655078123
      }
    ],
    "facts": {
      "name": "Aarav",
      "city": "Pune",
      "last_order_id": "ORD000266"
    }
  }
}
```

**4. INVALID: session_id missing (rejected)**

Request: `POST /ask`
```json
{
  "message": "Will I get any compensation for it?"
}
```
Response: HTTP 422, **5.0 ms**
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "Will I get any compensation for it?"
      }
    }
  ]
}
```

## Batch versus real-time prediction

`predict_one` was called 100 times on 100 random orders (`random_state=42`) after one untimed warm-up call; `predict_batch` was called once on `orders_clean.csv` (4000 orders). Loading `model_v2.pkl` from disk takes 76.7 ms once per process (the service loads it once and caches it).

| mode                                                                       |   orders scored |   total ms |   ms per order |
|:---------------------------------------------------------------------------|----------------:|-----------:|---------------:|
| predict_one (100 calls, model already loaded)                              |             100 |   2263.467 |         22.635 |
| predict_batch (one call, all orders, includes reading and writing the CSV) |            4000 |     89.033 |          0.022 |

Average time of one `predict_one` call: **22.635 ms**. Total time of `predict_batch` over all 4000 orders: **89.0 ms**. Batch is about 1017 times cheaper per order than single calls.

Agreement check: for 20 random orders, the in-memory probabilities returned by `predict_batch` and by `predict_one` differ by at most **0.00e+00** (required: within 1e-9). `predict_batch` flagged 538 of 4000 orders at RISK_THRESHOLD = 0.2.

**Which mode for which use case**

- **Batch:** a nightly list of yesterday's delivered orders ranked by refund risk, so care can check high-risk ones proactively (P12 review) before the customer complains; speed per order matters, latency does not.
- **Batch:** weekly monitoring and retraining checks (score distribution, refund rate by segment), which need the whole table at once.
- **Real-time (`predict_one` / `/predict-risk`):** a live chat or a care agent screen that needs a risk flag for the order the customer is talking about right now, within a fraction of a second.
- **Real-time (`/triage`, `/ask`):** every incoming message must be classified and answered while the customer waits; there is no batch of tickets to wait for.
- Reason: batch amortises feature building and model calls over thousands of rows, while real-time pays the per-call overhead but gives an answer inside the conversation.
