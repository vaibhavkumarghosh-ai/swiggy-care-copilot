"""Part E: the care agent. Perceive -> Reason -> Act -> Observe, with tools, memory and the mock LLM."""
import re

from src import llm
from src import memory as M
from src import tools
from src.text import classify_ticket, clean_text

RECALL_MIN_SCORE = 0.30     # a recalled earlier turn must be at least this similar to count as "the turn the customer means"

ORDER_CANDIDATE = re.compile(r"\bORD\d+\b", re.I)
VALID_ORDER = re.compile(r"^ORD\d{6}$")
LATE_RE = re.compile(r"\b(late|later|delay\w*|wait\w*|compensat\w*|credit|slow|took too long|taking too long)\b", re.I)
REFUND_RE = re.compile(r"\b(refund\w*|risk)\b", re.I)
POLICY_Q_RE = re.compile(r"\b(policy|policies|how long|timeline|allowed|rules?|fee)\b", re.I)
RECALL_RE = re.compile(r"\b(what did i (ask|say|tell|complain)|did i (ask|say)|earlier|previously|before that)\b", re.I)
FACTS_RE = re.compile(r"\b(my name|which order|what order|remind me|where am i from|which city)\b", re.I)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|namaste|good (morning|afternoon|evening))\b", re.I)

# The rule table (printed in docs/agent_report.md from this very list, so documentation and code cannot drift apart)
RULE_TABLE = [
    ("R0", "message is empty or only whitespace", "none", "refuse politely"),
    ("R1", "message contains an order-ID-like token (ORD + digits) that is not ORD + exactly 6 digits", "none", "refuse politely"),
    ("R2", "message contains a well-formed order ID (any ticket class)", "get_order_details, then check_delay_compensation (stop with a polite refusal if get_order_details returns an error)",
     "first context chunk = P01 compensation result"),
    ("R2b", "R2 and the message mentions refund or risk", "+ predict_refund_risk", "appended to the context"),
    ("R2c", "R2 and the message also asks a policy question (policy, how long, timeline, allowed, rule, fee)", "+ search_policy", "policy chunks appended after the tool chunks"),
    ("R3", "no ID in the message, memory holds an order ID, and the message is about lateness or compensation (late, delay, wait, compensation, credit ...)",
     "same tools as R2 using the remembered ID", "first context chunk = P01 compensation result"),
    ("R4a", "memory question about earlier turns (\"what did I ask ... earlier\")", "none (vector memory recall, top-2 by cosine similarity)", "first context chunk = [MEMORY] recalled turn"),
    ("R4b", "memory question about facts (my name, which order, where am I from, remind me)", "none (key facts)", "first context chunk = [MEMORY] key facts"),
    ("R5", "greeting or self-introduction without a question", "none", "first context chunk = [MEMORY] greeting"),
    ("R6", "anything else (policy question or complaint without an order)", "search_policy", "retrieved policy chunks; refuse if top score < MIN_SCORE"),
]
R4_ORDER = "Rules are checked in the order R0, R1, R2 (valid ID in message), R4 (memory), R3 (remembered ID and lateness), R5, R6."

REFUSE_EMPTY = "Sorry, I did not receive a message. Please tell me how I can help, and include your order ID (for example ORD000266) if it is about an order."
REFUSE_MALFORMED = "Sorry, '{bad}' is not a valid order ID. Order IDs look like ORD followed by exactly six digits, for example ORD000266. Please check it and send it again."
REFUSE_NOT_FOUND = "Sorry, I could not find order {oid}. Please check the order ID and try again, or contact care if you are sure it is correct."


def _step(thought, action, action_input, observation):
    return {"thought": thought, "action": action, "action_input": action_input, "observation": observation}


def perceive(message, session):
    cands = [c.upper() for c in ORDER_CANDIDATE.findall(message or "")]
    valid = [c for c in cands if VALID_ORDER.match(c)]
    bad = [c for c in cands if not VALID_ORDER.match(c)]
    cat, conf = (classify_ticket(message) if (message or "").strip() else (None, None))
    return {"text": message, "order_ids_found": cands, "valid_order_id": valid[0] if valid else None, "malformed_ids": bad,
            "category": cat, "confidence": conf}


_INTRO_WORDS = {"hi", "hello", "hey", "namaste", "good", "morning", "afternoon", "evening", "i", "am", "im", "my", "name", "is", "from"}


def _is_introduction(message, mem):
    """True when the message is only a greeting and/or "I am <name> from <city>" with nothing else to act on."""
    if "?" in message or not (GREETING_RE.search(message) or M._NAME.search(message)):
        return False
    known = {w.lower() for v in (mem.get_fact("name"), mem.get_fact("city")) if v for w in v.split()}
    leftover = [w for w in clean_text(message) if w not in _INTRO_WORDS and w not in known]
    return not leftover


def _compensation_text(order, comp):
    oid, d, p, a = order["order_id"], comp["delay_min"], order["promised_eta_min"], order["actual_delivery_min"]
    if comp["compensation_inr"] > 0:
        return (f"Order {oid} arrived {d} minutes after the promised time (promised {p}, actual {a}), so under policy P01 "
                f"you receive an INR {comp['compensation_inr']} wallet credit, added automatically within 24 hours.")
    if d > 0:
        return (f"Order {oid} was {d} minutes late (promised {p}, actual {a}), which is under the 30-minute threshold of policy P01, "
                "so no compensation applies (INR 0).")
    return f"Order {oid} arrived on time (delay {d} minutes; promised {p}, actual {a}), so no compensation applies under policy P01 (INR 0)."


def run_agent(message, session=None):
    """Handle one customer message. session is a Memory (one per conversation). Returns a dict with
    answer, trace (thought/action/action_input/observation entries) and bookkeeping fields."""
    mem = session if session is not None else M.Memory()
    message = message if isinstance(message, str) else ""
    # memory state BEFORE this turn: the prompt view and the recall must not contain the current message
    view = mem.history_for_prompt()
    recalled = mem.recall(message, k=2) if message.strip() else []
    stats = {"buffer_view_tokens": sum(M.tokens(t["text"]) for t in view), "dropped_from_view": len(view) < len(mem.buffer),
             "recalled": recalled}
    mem.update_facts(message)                       # key facts (name, city, last order) are available to this turn's answer
    trace, tools_called = [], []

    def finish(answer, route, p):
        mem.add_turn("user", message)
        mem.add_turn("AI", answer)
        stats["facts"] = dict(mem.facts)
        return {"answer": answer, "trace": trace, "route": route, "category": p["category"], "confidence": p["confidence"],
                "order_id": p["valid_order_id"], "tools_called": tools_called, "memory": stats}

    def act(thought, name, arg):
        res = tools.TOOLS[name](arg)
        tools_called.append(name)
        trace.append(_step(thought, name, {"query": arg} if name == "search_policy" else {"order_id": arg}, res))
        return res

    # ---------------------------------------------------------------- PERCEIVE
    p = perceive(message, mem)
    # ---------------------------------------------------------------- REASON (validation first)
    if not message.strip():
        trace.append(_step("R0: the message is empty, so there is nothing to act on.", "refuse", {}, "validation failed: empty message"))
        return finish(REFUSE_EMPTY, "R0", p)
    if p["malformed_ids"]:
        bad = p["malformed_ids"][0]
        trace.append(_step(f"R1: '{bad}' is not ORD + 6 digits; I must not guess an order, so no tool is called.", "refuse", {"order_id": bad},
                           "validation failed: malformed order ID"))
        return finish(REFUSE_MALFORMED.format(bad=bad), "R1", p)

    remembered = mem.get_fact("last_order_id")
    oid = p["valid_order_id"]
    is_recall = bool(RECALL_RE.search(message))
    is_facts = bool(FACTS_RE.search(message))
    chunks, route = [], None

    if oid:
        route = "R2"
    elif is_recall or is_facts:
        route = "R4a" if is_recall else "R4b"
    elif remembered and LATE_RE.search(message):
        route, oid = "R3", remembered
    elif _is_introduction(message, mem):
        route = "R5"
    else:
        route = "R6"

    # ---------------------------------------------------------------- ACT + OBSERVE
    if route in ("R2", "R3"):
        why = (f"{route}: the message has the well-formed order ID {oid}" if route == "R2" else
               f"R3: no ID in the message, but the customer is talking about lateness/compensation and I remember order {oid}")
        order = act(why + "; I look up the order first.", "get_order_details", oid)
        if "error" in order:
            trace.append(_step("The order lookup failed, so I stop here and refuse politely without calling any other tool.", "refuse", {"order_id": oid}, order["error"]))
            return finish(REFUSE_NOT_FOUND.format(oid=oid), route, p)
        comp = act("The order exists; policy P01 decides the compensation.", "check_delay_compensation", oid)
        chunks.append({"tag": "P01", "text": _compensation_text(order, comp)})
        chunks.append({"tag": "TOOL", "text": f"Order details: city {order['city']}, payment {order['payment_mode']}, value INR {order['order_value_inr']:.0f}, membership {order['membership_level']}."})
        if REFUND_RE.search(message):
            risk = act("R2b: the message is about a refund, so I also check the refund risk.", "predict_refund_risk", oid)
            if "error" not in risk:
                chunks.append({"tag": "TOOL", "text": f"Refund risk for {oid} is {risk['risk_probability']:.2f} (threshold {risk['risk_threshold']}), high risk: {risk['high_risk']}."})
        if POLICY_Q_RE.search(message):
            res = act("R2c: the message also asks a policy question, so I search the handbook.", "search_policy", message)
            chunks += [{"chunk_id": r["chunk_id"], "text": r["text"]} for r in res.get("results", [])]
        sufficient = True
    elif route in ("R4a", "R4b"):
        if route == "R4a":
            top = recalled[0] if recalled and recalled[0]["score"] >= RECALL_MIN_SCORE else None
            text = (f"In turn {top['turn']} you asked: \"{top['text']}\"" if top else "I could not find an earlier question like that in our conversation.")
            thought = "R4a: the customer asks about an earlier turn, so I use vector memory (cosine similarity over past user turns)."
            obs = {"recalled": [{"turn": r["turn"], "score": round(r["score"], 3), "text": r["text"]} for r in recalled]}
            action = "vector_memory_recall"
        else:
            parts = []
            if re.search(r"which order|what order|remind me", message, re.I):
                parts.append(f"the order you mentioned is {mem.get_fact('last_order_id')}" if mem.get_fact("last_order_id") else "I do not have an order ID from you yet")
            if re.search(r"my name|remind me", message, re.I):
                parts.append(f"your name is {mem.get_fact('name')}" if mem.get_fact("name") else "I do not have your name yet")
            if re.search(r"where am i from|which city", message, re.I):
                parts.append(f"you are from {mem.get_fact('city')}" if mem.get_fact("city") else "I do not have your city yet")
            text = "From our conversation: " + " and ".join(parts) + "." if parts else "I do not have that information yet."
            thought = "R4b: the customer asks for something they told me, so I answer from the key-facts dictionary."
            obs = {"facts": dict(mem.facts)}
            action = "key_facts_lookup"
        trace.append(_step(thought, action, {"query": message}, obs))
        chunks.append({"tag": "MEMORY", "text": text})
        sufficient = True
    elif route == "R5":
        name, city = mem.get_fact("name"), mem.get_fact("city")
        who = (f"Hello {name}" + (f" from {city}" if city else "")) if name else "Hello"
        trace.append(_step("R5: this is a greeting or introduction, so no tool is needed; I greet using the key facts.", "greet", {"facts": dict(mem.facts)}, "greeting prepared"))
        chunks.append({"tag": "MEMORY", "text": f"{who}, nice to meet you. How can I help you today? Send your order ID if it is about an order."})
        sufficient = True
    else:
        res = act("R6: no order and no memory question, so this is a policy question or complaint; I search the handbook.", "search_policy", message)
        results = res.get("results", [])
        sufficient = bool(results) and results[0]["score"] >= llm.MIN_SCORE
        chunks = [{"chunk_id": r["chunk_id"], "text": r["text"]} for r in results]

    answer = llm.mock_llm(llm.build_prompt(message, chunks, view, sufficient=sufficient, facts=dict(mem.facts), recalled=recalled))
    trace.append(_step("Observe: the tool results and memory are in the Context; the mock LLM answers from the first chunk only.", "mock_llm",
                       {"context_tags": [c.get("tag") or c["chunk_id"] for c in chunks], "sufficient": sufficient}, answer))
    return finish(answer, route, p)
