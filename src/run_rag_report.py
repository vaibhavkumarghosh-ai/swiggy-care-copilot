"""Part D: builds the stores, evaluates retrieval, calibrates MIN_SCORE and writes docs/rag_report.md.

Run from the repo root (needs the MiniLM model):   python -m src.run_rag_report
"""
import json
import os

import numpy as np
import pandas as pd

from src import llm, rag
from src import text as T
from src.reporting import md, report_path, update_results, write

# Extra queries used ONLY to choose MIN_SCORE (kept apart from the 15 evaluation questions)
CAL_IN = [
    ("Delivery came 40 minutes behind the promised time, is there a credit?", "P01"),
    ("When will a card refund show up on my statement?", "P02"),
    ("The restaurant sent the wrong dish, what can I do?", "P03"),
    ("My curry had spilled and tasted stale, can I complain?", "P04"),
    ("Money left my account but no order was confirmed", "P05"),
    ("Is cash on delivery available for very large orders?", "P06"),
    ("What happens if I cancel after the restaurant accepted?", "P07"),
    ("My coupon was rejected at checkout", "P08"),
    ("How can I unlock my account after wrong password attempts?", "P09"),
    ("The screen goes blank when I open the app", "P10"),
    ("What perks do Gold members have?", "P11"),
    ("My complaint is still unresolved, can it be escalated?", "P12"),
]
CAL_OUT = ["Who won the cricket world cup?", "What is the weather in Delhi tomorrow?", "Translate good morning into French",
           "How do I bake a chocolate cake?", "Tell me a joke about cats", "What is the price of Bitcoin today?",
           "Which smartphone is best to buy this year?", "How many moons does Jupiter have?", "Explain how photosynthesis works",
           "Suggest a movie to watch tonight", "How do I book a flight to Goa?", "Which restaurant makes the best biryani in town?"]

# one phrase per question: the vocabulary gap that defeats exact-word matching (used only where keyword fails and semantic succeeds)
VOCAB_GAP = {
    1: "\"reached after an hour\" vs the handbook's \"arrives 60 minutes or more after the promised ETA\" (hour vs minutes, reached vs arrives, wait vs compensation)",
    2: "\"money back in my bank account\" vs \"refunds go back to the original payment method\" (money/bank account vs refund/payment method)",
    3: "\"forgot to include my raita\" vs \"missing or incorrect item\" (a specific dish name and \"forgot to include\" vs \"missing\")",
    4: "no gap: the shared word \"cold\" already works",
    5: "\"debited ... did not go through\" vs \"deducted ... not confirmed\" (debited vs deducted, go through vs confirmed)",
    6: "\"pay by cash ... rupee\" vs \"Cash on Delivery ... INR\" (rupee vs INR; only one matching word, \"cash\", loses to generic \"order\")",
    7: "no gap: \"charge\", \"order\" and \"placing\" are shared",
    8: "\"coupons\" vs \"promo codes\" (a pure synonym, zero shared words)",
    9: "no gap: \"registered\" and \"number\" are shared",
    10: "no gap: the shared word \"app\" already works",
    11: "no gap: \"Gold\", \"members\" and \"delivery\" are shared",
    12: "\"nobody solved ... three days ... who do I talk to\" vs \"unresolved for 48 hours is escalated to a senior care executive\" (solved vs unresolved, three days vs 48 hours, talk to vs escalated)",
}
NEIGHBOURS = {
    frozenset({"P01", "P04"}): "both are about a time limit after delivery (minutes/hours)",
    frozenset({"P02", "P05"}): "both are about money returning to the customer's payment method",
    frozenset({"P02", "P07"}): "cancellation questions also talk about money coming back",
    frozenset({"P03", "P04"}): "both are complaints about what was delivered, with a reporting window",
    frozenset({"P05", "P06"}): "both are payment topics",
    frozenset({"P06", "P11"}): "both set an INR threshold on orders",
    frozenset({"P09", "P10"}): "both are account/app support wording",
    frozenset({"P01", "P12"}): "both talk about hours and waiting",
    frozenset({"P07", "P08"}): "both are about what happens when placing an order",
}


def choose_min_score(in_scores, out_scores):
    """Cut-off with the fewest calibration errors (in-scope refused + out-of-scope accepted); ties -> widest empty gap."""
    pts = sorted(set(in_scores) | set(out_scores))
    cands = [(pts[i] + pts[i + 1]) / 2 for i in range(len(pts) - 1)]
    best = None
    for c in cands:
        errs = sum(s < c for s in in_scores) + sum(s >= c for s in out_scores)
        lo = max([s for s in pts if s < c], default=0)
        hi = min([s for s in pts if s >= c], default=1)
        key = (errs, -(hi - lo))
        if best is None or key < best[0]:
            best = (key, c, errs)
    return best[1], best[2]


def main():
    enc = T.encoder_name()
    text = rag.load_policy_text()
    sec, fx = rag.section_chunks(text), rag.fixed_chunks(text)
    sec_store, fx_store = rag.get_store("section"), rag.get_store("fixed")
    R = ["# RAG Report (Part D)\n", f"**Encoder used for every number below: {enc}**\n"]
    if T.using_standin():
        R.insert(1, "> **STAND-IN ENCODER: this file is a code test, not a result. Do not submit it.**\n")

    # ---------------------------------------------------------- 1 chunking
    ex = [c for c in fx if any(rag.split_flags(c, text))][:3]
    R.append("## 1. Chunking\n")
    R.append(md(pd.DataFrame({"chunker": ["section (one chunk per policy, ID kept)", "fixed-size (200 characters)"],
                              "chunks": [len(sec), len(fx)]}), index=False, int_cols=["chunks"]) + "\n")
    R.append(f"The handbook has {len(text)} characters. Three fixed-size chunks that begin or end in the middle of a word:\n")
    for c in ex:
        st, en = rag.split_flags(c, text)
        spans = rag.overlapping_policies(c, sec)
        where = " and ".join(([f"begins mid-word (\"{c['text'][:14]}...\")"] if st else []) + ([f"ends mid-word (\"...{c['text'][-14:]}\")"] if en else []))
        R.append(f"- **{c['chunk_id']}** (characters {c['start']} to {c['end']}) {where}; it spans {', '.join(spans) if spans else 'the title only'}.\n"
                 f"  ```\n  {c['text']!r}\n  ```")
    R.append("\n**Effect on meaning:** a cut inside a word leaves fragments such as `paym` or `ent` that the tokenizer splits into meaningless pieces, "
             "and a chunk that straddles two sections (above) mixes two topics into one vector, so it matches neither well. "
             "The `## P03 - ...` heading is often separated from its body, so the policy ID and the rule it labels can end up in different chunks. "
             "The section chunker avoids all of this because each chunk is one complete rule that keeps its ID.\n")

    # ---------------------------------------------------------- 2 embeddings / cosine
    assert np.array([e["vector"] for e in sec_store]).shape[1] == 384 and np.array([e["vector"] for e in fx_store]).shape[1] == 384
    rng = np.random.default_rng(42)
    vecs = np.vstack([[e["vector"] for e in sec_store], [e["vector"] for e in fx_store], rng.standard_normal((10, 384))])
    worst, npairs = rag.verify_cosine(vecs, n_pairs=40)
    assert worst < 1e-6
    R.append("## 2. Embeddings and cosine similarity\n")
    R.append(f"Section chunks: matrix {len(sec_store)} x 384; fixed-size chunks: {len(fx_store)} x 384 (both asserted to have 384 columns). "
             f"`cosine_sim(a, b)` (dot product divided by the two magnitudes) was compared with `sklearn.metrics.pairwise.cosine_similarity` on **{npairs} vector pairs** "
             f"(real chunk vectors and random vectors): **largest absolute difference = {worst:.2e}** (required below 1e-6).\n")

    # ---------------------------------------------------------- 3 store + retrieve
    R.append("## 3. Store and retrieve\n")
    e0 = sec_store[0]
    R.append(f"The section store is the plain JSON-lines file `data/processed/policy_store.jsonl` (one line per chunk: `chunk_id`, `text`, `vector` of {len(e0['vector'])} numbers, `encoder`). "
             f"First entry: id `{e0['chunk_id']}`, text \"{e0['text'][:50].replace(chr(10), ' ')}...\", vector starts `{[round(x, 4) for x in e0['vector'][:4]]}`.\n")
    q = "Can I use two coupons together?"
    r = rag.retrieve(q, k=3)
    assert [x["score"] for x in r] == sorted([x["score"] for x in r], reverse=True)
    R.append(f"`retrieve(\"{q}\", k=3)` (scores in descending order):\n")
    R.append(md(pd.DataFrame([{"rank": i + 1, "chunk_id": x["chunk_id"], "score": x["score"], "text": x["text"].split(chr(10))[0]} for i, x in enumerate(r)]), index=False, int_cols=["rank"]) + "\n")

    # ---------------------------------------------------------- 4 evaluation
    rows, h = [], {"semantic (section)": [0, 0], "semantic (fixed-size)": [0, 0], "keyword baseline (section)": [0, 0]}
    per_q = []
    sec_by_id = {c["chunk_id"]: c for c in sec}
    fx_by_id = {c["chunk_id"]: c for c in fx}
    for i, (qq, pol) in enumerate(rag.EVAL_QUESTIONS, 1):
        sem, fxr, kw = rag.retrieve(qq, 3), rag.retrieve(qq, 3, store="fixed"), rag.keyword_retrieve(qq, sec, 3)
        fx_ok = lambda cid: pol in rag.overlapping_policies(fx_by_id[cid], sec)
        res = {"semantic (section)": ([x["chunk_id"] == pol for x in sem]),
               "semantic (fixed-size)": ([fx_ok(x["chunk_id"]) for x in fxr]),
               "keyword baseline (section)": ([x["chunk_id"] == pol for x in kw])}
        for m, flags in res.items():
            h[m][0] += bool(flags and flags[0])
            h[m][1] += any(flags)
        mark = lambda ok: "OK" if ok else "MISS"
        rows.append({"#": i, "question": qq, "correct": pol,
                     "semantic section top-1": f"{sem[0]['chunk_id']} ({sem[0]['score']:.2f}) {mark(res['semantic (section)'][0])}",
                     "semantic fixed top-1": f"{fxr[0]['chunk_id']} -> {'+'.join(rag.overlapping_policies(fx_by_id[fxr[0]['chunk_id']], sec)) or 'title'} ({fxr[0]['score']:.2f}) {mark(res['semantic (fixed-size)'][0])}",
                     "keyword top-1": (f"{kw[0]['chunk_id']} ({int(kw[0]['score'])} words) {mark(res['keyword baseline (section)'][0])}" if kw else "none MISS")})
        per_q.append({"i": i, "q": qq, "pol": pol, "sem": sem, "kw": kw, "res": res})
    summ = pd.DataFrame([{"method": m, "hit@1": f"{a}/12 ({a/12*100:.1f} %)", "hit@3": f"{b}/12 ({b/12*100:.1f} %)"} for m, (a, b) in h.items()])
    R.append("## 4. Retrieval evaluation (12 labelled in-scope questions)\n")
    R.append("A section hit means the correct policy ID; a fixed-size chunk counts as correct if its characters overlap the correct policy's section (the table shows the policies a fixed chunk overlaps). "
             "The keyword baseline scores a chunk by the number of distinct query words (lowercased, stop words removed) it contains; chunks with zero matches are not returned and ties keep handbook order.\n")
    R.append(md(summ, index=False) + "\n")
    R.append("Top-1 result of each method for every question:\n")
    R.append(md(pd.DataFrame(rows), index=False, int_cols=["#"]) + "\n")
    R.append("**Keyword fails, semantic succeeds (top-1), and the vocabulary gap:**\n")
    gaps = [p for p in per_q if not (p["res"]["keyword baseline (section)"] and p["res"]["keyword baseline (section)"][0]) and p["res"]["semantic (section)"][0]]
    R += [f"- Q{p['i']} ({p['pol']}): {VOCAB_GAP[p['i']]}." for p in gaps] or ["- none"]
    R.append("\n**Semantic retrieval fails (top-1 wrong), and the likely reason:**\n")
    fails = [p for p in per_q if not p["res"]["semantic (section)"][0]]
    for p in fails:
        ids = [x["chunk_id"] for x in rag.retrieve(p["q"], 12)]
        top, allr = p["sem"][0], rag.retrieve(p["q"], 12)
        crank = ids.index(p["pol"]) + 1
        cscore = next(x["score"] for x in allr if x["chunk_id"] == p["pol"])
        near = NEIGHBOURS.get(frozenset({top["chunk_id"], p["pol"]}))
        sw_t, sw_c = rag.shared_words(p["q"], top["text"]), rag.shared_words(p["q"], sec_by_id[p["pol"]]["text"])
        R.append(f"- Q{p['i']} (correct {p['pol']}): top-1 was {top['chunk_id']} ({top['score']:.2f}); the correct policy ranked {crank} ({cscore:.2f}). "
                 + (f"Likely reason: {near}. " if near else "Likely reason: the wording sits closer to the other policy's topic. ")
                 + f"Question words shared with {top['chunk_id']}: {sw_t or 'none'}; with {p['pol']}: {sw_c or 'none'}.")
    if not fails:
        R.append("- none: semantic section retrieval was correct at rank 1 for all 12 questions.")
    R.append("")
    fixed_fail = sum(1 for p in per_q if not p["res"]["semantic (fixed-size)"][0])
    R.append(f"Fixed-size chunks do worse or equal to section chunks when sentences are cut ({h['semantic (fixed-size)'][0]}/12 vs {h['semantic (section)'][0]}/12 at top-1; {fixed_fail} fixed-size top-1 misses), as expected from section 1.\n")

    # ---------------------------------------------------------- 5 prompt + mock LLM
    sq = "Can I use two coupons together?"
    pr = llm.build_prompt(sq, rag.retrieve(sq, 2), [])
    assert pr == llm.build_prompt(sq, rag.retrieve(sq, 2), []) and llm.mock_llm(pr) == llm.mock_llm(pr)
    for sec_name in ["## Goal", "## Context", "## Constraint", "## Format", "## Example"]:
        assert sec_name in pr
    R.append("## 5. Prompt and mock LLM\n")
    R.append("`build_prompt(query, chunks, history)` fills `prompts/system_prompt.md` (Goal, Context with source tags, History, Constraint, Format, two worked Examples). "
             "`mock_llm(prompt)` reads only the Context section, never calls a network service, and returns the same output for the same prompt (checked above in code). Prompt for the question \"" + sq + "\" with the top-2 chunks:\n")
    R.append("```\n" + pr + "\n```\n")
    R.append(f"`mock_llm` output: `{llm.mock_llm(pr)}`\n")

    # ---------------------------------------------------------- 6 calibration + hallucination check
    cal_in = [rag.retrieve(q_, 1)[0] for q_, _ in CAL_IN]
    cal_out = [rag.retrieve(q_, 1)[0] for q_ in CAL_OUT]
    in_s, out_s = [c["score"] for c in cal_in], [c["score"] for c in cal_out]
    ms, cal_err = choose_min_score(in_s, out_s)
    llm.MIN_SCORE = ms
    if not T.using_standin():
        os.makedirs("data/processed", exist_ok=True)
        json.dump({"min_score": round(ms, 4), "calibrated_on": f"{len(CAL_IN)} in-scope + {len(CAL_OUT)} out-of-scope extra queries", "encoder": enc},
                  open(llm.CONFIG_PATH, "w"), indent=2)
    R.append("## 6. Hallucination check and MIN_SCORE\n")
    R.append(f"**How MIN_SCORE was chosen.** To avoid tuning on the test queries, the threshold was fitted on {len(CAL_IN)} extra in-scope paraphrases and {len(CAL_OUT)} extra out-of-scope questions "
             f"(not among the 15 below). Top-1 cosine scores: in-scope min {min(in_s):.3f}, mean {np.mean(in_s):.3f}; out-of-scope max {max(out_s):.3f}, mean {np.mean(out_s):.3f}. "
             f"The cut-off with the fewest calibration errors ({cal_err} errors), placed in the middle of the widest empty gap, is **MIN_SCORE = {ms:.3f}**. "
             "It is saved to `data/processed/rag_config.json` and read by `src/llm.py`; one value is applied to all 15 queries.\n")
    cal_tab = pd.DataFrame([{"query": q_, "kind": "in-scope", "top-1": c["chunk_id"], "score": c["score"], "correct policy": (c["chunk_id"] == p_)}
                            for (q_, p_), c in zip(CAL_IN, cal_in)] +
                           [{"query": q_, "kind": "out-of-scope", "top-1": c["chunk_id"], "score": c["score"], "correct policy": ""} for q_, c in zip(CAL_OUT, cal_out)])
    R.append("Calibration queries:\n")
    R.append(md(cal_tab, index=False) + "\n")
    out15, n_corr, n_wrong_refuse, n_wrong_policy, n_refused = [], 0, 0, 0, 0
    for qq, pol in rag.EVAL_QUESTIONS:
        d = llm.answer_with_details(qq)
        cited = d["answer"].rsplit("[", 1)[-1].rstrip("]") if d["sufficient"] else "refused"
        status = "correct" if cited == pol else ("wrongly refused" if not d["sufficient"] else f"wrong policy ({cited})")
        n_corr += status == "correct"; n_wrong_refuse += status == "wrongly refused"; n_wrong_policy += status.startswith("wrong policy")
        out15.append({"query": qq, "kind": "in-scope", "expected": pol, "top-1 chunk": d["top_chunk_id"], "top-1 score": d["top_score"], "answer": cited, "status": status})
    for qq in rag.OOS_QUESTIONS:
        d = llm.answer_with_details(qq)
        ok = d["answer"] == llm.NO_POLICY
        n_refused += ok
        out15.append({"query": qq, "kind": "out-of-scope", "expected": "refuse", "top-1 chunk": d["top_chunk_id"], "top-1 score": d["top_score"],
                      "answer": "refused" if ok else d["answer"][:30], "status": "correctly refused" if ok else "WRONGLY ANSWERED"})
    R.append(f"**MIN_SCORE = {ms:.3f}.** Top-1 score and result for the 15 evaluation queries:\n")
    R.append(md(pd.DataFrame(out15), index=False) + "\n")
    R.append(f"- In-scope questions answered with the correct policy ID: **{n_corr} of 12**.")
    R.append(f"- In-scope questions wrongly refused by the threshold: **{n_wrong_refuse} of 12** (plus {n_wrong_policy} answered with a wrong policy).")
    R.append(f"- Out-of-scope questions correctly refused with exactly \"{llm.NO_POLICY}\": **{n_refused} of 3**.\n")

    # ---------------------------------------------------------- 7 RAG vs fine-tuning
    R.append("## 7. RAG versus fine-tuning\n")
    R += ["1. The care handbook changes often: the 30-minute and 60-minute delay limits or the INR 50 and INR 100 credits can be edited at any time.",
          "2. With retrieval, a change is one edit to `policies.md` and a re-embedding of one chunk; the very next question already sees the new rule.",
          "3. With fine-tuning, the rule is baked into the weights, so every change needs a new training run, a new evaluation and a new deployment.",
          "4. A fine-tuned model can keep answering with the old threshold with full confidence, and nobody can tell which sentence it came from.",
          "5. Retrieval returns the policy ID and the exact text, so each answer is auditable and can be cited, as this project's prompt requires.",
          "6. Retrieval also lets the system refuse (score below MIN_SCORE) instead of inventing a rule, which a fine-tuned model has no built-in way to do.",
          "7. A trained model is the better tool for **refund-risk scoring (Part B)**: it must learn a pattern from thousands of past orders (delay, rating, segment), which is not written in any document and cannot be looked up.",
          "8. Part C's ticket routing is the same kind of task: the label comes from learned word patterns, not from a stored fact.\n"]
    write(report_path("docs/rag_report.md"), "\n".join(R))
    update_results("rag", {"semantic_section_hit1": h["semantic (section)"][0], "semantic_section_hit3": h["semantic (section)"][1],
                           "semantic_fixed_hit1": h["semantic (fixed-size)"][0], "semantic_fixed_hit3": h["semantic (fixed-size)"][1],
                           "keyword_hit1": h["keyword baseline (section)"][0], "keyword_hit3": h["keyword baseline (section)"][1],
                           "min_score": round(ms, 4), "in_scope_correct": int(n_corr), "in_scope_wrongly_refused": int(n_wrong_refuse),
                           "oos_refused": int(n_refused)})
    return {"hits": h, "min_score": ms, "correct": n_corr, "wrongly_refused": n_wrong_refuse, "oos_refused": n_refused}


if __name__ == "__main__":
    print(main())
