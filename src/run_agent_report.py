"""Part E: runs the validation cases, the 12-turn scripted session and the 8 scenarios; writes docs/agent_report.md.

Run from the repo root (needs the MiniLM model):   python -m src.run_agent_report
"""
import pandas as pd

from src import agent as A
from src import llm
from src import memory as M
from src import text as T
from src.reporting import md, report_path, update_results, write

SESSION = [
    "Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?", "How do I change my registered mobile number?",
    "Do Gold members get free delivery?", "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?", "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
# message, expected delay, expected INR (None = no amount), note
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100, "delay 104, INR 100, policy P01"),
    ("Order ORD000047 arrived late", 58, 50, "delay 58, INR 50, policy P01"),
    ("ORD000009 reached after a long wait", 30, 50, "delay 30, INR 50, policy P01"),
    ("ORD000001 was a bit late", 29, 0, "delay 29, INR 0"),
    ("ORD000002 was fine, just checking the status", 8, 0, "delay 8, INR 0"),
    ("ORD999999 never reached me", None, None, "only get_order_details called (not-found error), then a polite refusal"),
    ("Where is ORD00026?", None, None, "malformed ID rejected, no tool called at all"),
    ("How long does a card refund take?", None, None, "no order ID, search_policy used, policy P02 cited"),
]


def tool_obs(res, name):
    return next((t["observation"] for t in res["trace"] if t["action"] == name), None)


def fmt_trace(res):
    out = []
    for t in res["trace"]:
        obs = str(t["observation"])
        out.append(f"- thought: {t['thought']}\n  - action: `{t['action']}`  input: `{t['action_input']}`\n  - observation: {obs[:230]}{'...' if len(obs) > 230 else ''}")
    return "\n".join(out)


def main():
    enc = T.encoder_name()
    R = ["# Agent Report (Part E)\n", f"**Encoder used for every number below: {enc}**\n"]
    if T.using_standin():
        R.insert(1, "> **STAND-IN ENCODER: this file is a code test, not a result. Do not submit it.**\n")

    # ------------------------------------------------ rule table
    R.append("## 1. How the agent decides (rule table, printed from `RULE_TABLE` in `src/agent.py`)\n")
    R.append("Each turn runs **Perceive** (raw text, order IDs found by the regex `\\bORD\\d+\\b`, ticket category from `classify_ticket`), **Reason** (validate, then pick tools by the rules below, "
             "recording a Thought), **Act** (call the tools) and **Observe** (tool results go into the Context of `build_prompt`; `mock_llm` answers from the first chunk). "
             "Every trace entry has `thought`, `action`, `action_input`, `observation`.\n")
    R.append(md(pd.DataFrame(A.RULE_TABLE, columns=["rule", "condition", "tools / action", "what the answer is built from"]), index=False) + "\n")
    R.append(A.R4_ORDER + " The ticket class is used only for reporting; it never overrides an order ID. "
             "Refusals for R0, R1 and a not-found order are fixed polite sentences written by the agent (no tool results exist to put in a Context). "
             "If a message holds several well-formed IDs the first is used for the tools; the memory keeps the last one mentioned.\n")

    # ------------------------------------------------ validation cases
    R.append("## 2. Validation behaviour\n")
    val = [("Malformed order ID", "My order ORD00026 is very late"), ("Empty message", "   "), ("Well-formed ID that does not exist", "ORD999999 never reached me")]
    v_ok = []
    for title, msg in val:
        r = A.run_agent(msg, M.Memory())
        v_ok.append(len(r["tools_called"]) if title != "Well-formed ID that does not exist" else r["tools_called"] == ["get_order_details"])
        R.append(f"### {title}: `{msg!r}`\n")
        R.append(f"- Tools called: {r['tools_called'] or 'none'}\n- Answer: {r['answer']}\n- Trace:\n{fmt_trace(r)}\n")
    assert v_ok[0] == 0 and v_ok[1] == 0 and v_ok[2] is True

    # ------------------------------------------------ scripted session
    mem = M.Memory()
    R.append("## 3. Scripted 12-turn session (one `Memory`)\n")
    R.append(f"Context-window guard: `MAX_CONTEXT_TOKENS = {M.MAX_CONTEXT_TOKENS}` (tokens = whitespace-separated words). "
             "\"Buffer view\" is what `history_for_prompt()` gave the prompt for that turn (the previous turns that fit).\n")
    turns, max_view = [], 0
    for i, msg in enumerate(SESSION, 1):
        r = A.run_agent(msg, mem)
        st = r["memory"]
        max_view = max(max_view, st["buffer_view_tokens"], mem.buffer_view_tokens())
        turns.append(r)
        rec = "; ".join(f"turn {x['turn']} (cos {x['score']:.3f})" for x in st["recalled"]) or "none"
        R.append(f"**Turn {i} - user:** {msg}\n\n- **Answer:** {r['answer']}\n- Rule: {r['route']}; tools called: {r['tools_called'] or 'none'}; ticket class: {r['category']}\n"
                 f"- Buffer view: {st['buffer_view_tokens']} tokens; older turns dropped from the view: **{'yes' if st['dropped_from_view'] else 'no'}** (buffer holds {len(mem.buffer) - 2} earlier entries)\n"
                 f"- Recalled turns (top-2 by similarity): {rec}\n- Key facts after the turn: {st['facts']}\n")
    t3, t11, t12 = turns[2], turns[10], turns[11]
    rec12 = t12["memory"]["recalled"][0] if t12["memory"]["recalled"] else None
    checks = {
        "Turn 3 answered from the remembered order with delay 104 and INR 100": "104" in t3["answer"] and "100" in t3["answer"] and "ORD000266" in t3["answer"] and t3["tools_called"] == ["get_order_details", "check_delay_compensation"],
        "Turn 11 names ORD000266 and Aarav": "ORD000266" in t11["answer"] and "Aarav" in t11["answer"],
        "Turn 11 came after older turns were dropped from the buffer view": t11["memory"]["dropped_from_view"],
        "Turn 12 names turn 6 and the registered mobile number question": "turn 6" in t12["answer"] and "registered mobile number" in t12["answer"],
        f"The buffer view never exceeded {M.MAX_CONTEXT_TOKENS} tokens (largest seen: {max_view})": max_view <= M.MAX_CONTEXT_TOKENS,
    }
    R.append("### Memory components that supplied the answers\n")
    R.append(f"- **Turn 3:** no order ID in the message; the order ORD000266 came from the **key-facts dictionary** (`last_order_id`, set in turn 2), then the tools computed delay {t3['trace'][1]['observation'].get('delay_min')} and INR {t3['trace'][1]['observation'].get('compensation_inr')} (policy P01).")
    R.append(f"- **Turn 11:** answered from the **key facts** (order and name) because the buffer view had already dropped turns 1 and 2 (dropped from view: {t11['memory']['dropped_from_view']}); nothing was ever deleted from the facts or the vector memory.")
    R.append(f"- **Turn 12:** answered by **vector-memory recall**: " + (f"turn {rec12['turn']} with cosine similarity {rec12['score']:.3f} (\"{rec12['text']}\")." if rec12 else "nothing recalled."))
    R.append("\n### Checks\n")
    R += [f"- {'PASS' if ok else 'FAIL'}: {k}" for k, ok in checks.items()]
    R.append("")

    # ------------------------------------------------ scenarios
    rows, n_ok = [], 0
    for i, (msg, e_delay, e_inr, note) in enumerate(SCENARIOS, 1):
        r = A.run_agent(msg, M.Memory())
        comp = tool_obs(r, "check_delay_compensation")
        delay, inr = (comp.get("delay_min"), comp.get("compensation_inr")) if comp and "error" not in comp else (None, None)
        if i <= 5:
            ok = delay == e_delay and inr == e_inr and r["tools_called"][:2] == ["get_order_details", "check_delay_compensation"]
        elif i == 6:
            ok = r["tools_called"] == ["get_order_details"] and "error" in (tool_obs(r, "get_order_details") or {}) and r["answer"].startswith("Sorry")
        elif i == 7:
            ok = r["tools_called"] == [] and r["answer"].startswith("Sorry")
        else:
            ok = r["tools_called"] == ["search_policy"] and r["answer"].endswith("[P02]")
        n_ok += ok
        rows.append({"#": i, "message": msg, "tools called": ", ".join(r["tools_called"]) or "none", "delay_min": delay if delay is not None else "-",
                     "INR": inr if inr is not None else "-", "answer ends with": r["answer"][-6:], "expected": note, "match": "yes" if ok else "NO"})
    R.append("## 4. Scenario evaluation (fresh session each)\n")
    R.append(md(pd.DataFrame(rows), index=False, int_cols=["#"]) + "\n")
    R.append(f"**{n_ok} of 8 scenarios match the expected result.**\n")

    # ------------------------------------------------ single vs several
    R.append("## 5. Single agent or several\n")
    R += ["1. A single agent is enough here: every message is one short exchange that needs at most four small, fast tools and one shared memory.",
          "2. All steps share the same state (key facts, buffer, recalled turns), and splitting would force that state to be passed between agents on every turn.",
          "3. One rule table is easy to read, test and audit; the eight scenarios above test the whole behaviour in one place.",
          "4. I would split it when the tools become slow, risky or owned by different teams, or when one context window can no longer hold all instructions and tool outputs.",
          "5. A split would give three agents: a **Triage agent** (validates, classifies, picks the route; hands over message, order ID, category and confidence), "
          "a **Resolution agent** (runs get_order_details, check_delay_compensation, predict_refund_risk; hands over the tool results and the compensation decision), "
          "and a **Policy and Answer agent** (search_policy, builds the prompt, writes the answer with citations; receives the tool results and key facts).",
          "6. Anything touching money or high refund risk (P12) would also need a separate human-review step before the reply is sent."]
    write(report_path("docs/agent_report.md"), "\n".join(R))
    update_results("agent", {"scenarios_matching": int(n_ok), "scenarios_total": 8, "session_checks_passed": int(sum(checks.values())), "session_checks_total": len(checks)})
    return {"scenarios": n_ok, "checks": checks}


if __name__ == "__main__":
    print(main())
