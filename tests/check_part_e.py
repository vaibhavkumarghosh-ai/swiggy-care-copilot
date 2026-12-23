"""Acceptance checks for Part E (works with the real encoder or CARE_ENCODER=standin)."""
from src import tools
from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

# tools
assert [tools.compensation_for_delay(d) for d in (-5, 0, 29, 30, 59, 60, 104)] == [0, 0, 0, 50, 50, 100, 100]
o = tools.get_order_details("ORD000266")
assert o["delay_min"] == 104 and o["promised_eta_min"] == 30 and o["actual_delivery_min"] == 134 and {"city", "payment_mode", "order_value_inr", "membership_level"} <= set(o)
assert tools.check_delay_compensation("ORD000266") == {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}
assert tools.check_delay_compensation("ORD000009")["compensation_inr"] == 50 and tools.check_delay_compensation("ORD000001")["compensation_inr"] == 0
assert "error" in tools.get_order_details("ORD999999") and "error" in tools.get_order_details("ORD00026") and "error" in tools.check_delay_compensation("nope")
rk = tools.predict_refund_risk("ORD000266")
assert 0 <= rk["risk_probability"] <= 1 and isinstance(rk["high_risk"], bool)
assert len(tools.search_policy("refund timeline")["results"]) == 3
print("tools OK (P01 boundaries 29/30/59/60, errors, risk, search)")

# agent
for msg, expect_tools in [("   ", []), ("My order ORD00026 is late", []), ("ORD999999 never reached me", ["get_order_details"])]:
    r = run_agent(msg, Memory())
    assert r["tools_called"] == expect_tools and r["answer"].startswith("Sorry"), (msg, r["tools_called"])
r = run_agent("ORD000266 was delivered so late, what do I get?", Memory())
assert r["tools_called"][:2] == ["get_order_details", "check_delay_compensation"] and "104" in r["answer"] and "100" in r["answer"] and r["answer"].endswith("[P01]")
assert all(set(t) == {"thought", "action", "action_input", "observation"} for t in r["trace"])
m = Memory()
run_agent("Hi, I am Aarav from Pune.", m); run_agent("My order ORD000266 was very late.", m)
r3 = run_agent("Will I get any compensation for it?", m)
assert r3["tools_called"] == ["get_order_details", "check_delay_compensation"] and "ORD000266" in r3["answer"] and "104" in r3["answer"]
assert m.get_fact("name") == "Aarav" and m.get_fact("city") == "Pune" and m.get_fact("last_order_id") == "ORD000266" and m.get_fact("nothing", "none") == "none"
# an introduction must not swallow a real complaint
assert run_agent("Hi, the app crashes", Memory())["route"] == "R6"
print("agent routing, refusals, remembered order and trace format OK")

# memory guard
big = Memory()
for i in range(30):
    big.add_turn("user", "word " * 40); big.add_turn("AI", "reply " * 40)
assert big.buffer_view_tokens() <= MAX_CONTEXT_TOKENS and big.dropped_from_view() and len(big.buffer) == 60 and len(big.vector) == 30
print("memory: buffer view", big.buffer_view_tokens(), "<=", MAX_CONTEXT_TOKENS, "tokens; nothing deleted from buffer or vector memory")
print("Part E checks passed")
