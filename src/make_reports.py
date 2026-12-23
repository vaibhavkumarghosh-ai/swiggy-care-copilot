"""Builds every report that needs the real all-MiniLM-L6-v2 encoder, then refreshes the README results table.

Run from the repo root (internet needed once, to download the model):   python -m src.make_reports
Order: docs/rag_report.md (also calibrates MIN_SCORE) -> docs/agent_report.md -> docs/api_log.md -> README results table.
"""
import json
import os
import re

from src import text as T

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
PENDING = "pending: run `python -m src.make_reports`"


def _g(d, *keys, default=PENDING):
    for k in keys:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def readme_table(res):
    m, t, r, a, f = (res.get(k, {}) for k in ("modelling", "text", "rag", "agent", "api"))
    rows = [
        ("B", "Refund-risk champion (cross-validated choice)", f"{_g(m, 'champion')}; test ROC AUC {_g(m, 'test_roc_auc')}"),
        ("B", f"At RISK_THRESHOLD = {_g(m, 'threshold')} (cheapest of 0.2/0.3/0.4/0.5)",
         f"precision {_g(m, 'test_precision')}, recall {_g(m, 'test_recall')}, F1 {_g(m, 'test_f1')}, total cost INR {_g(m, 'total_cost_inr')}"),
        ("C", "Ticket classifier 1: TF-IDF + logistic regression", f"test macro-F1 {_g(t, 'tfidf_macro_f1')}"),
        ("C", "Ticket classifier 2: MiniLM embeddings + PyTorch network", f"test macro-F1 {_g(t, 'mlp_macro_f1')}"),
        ("C", "Classifier used for routing", _g(t, "chosen")),
        ("D", "Retrieval hit@1 / hit@3 (12 questions): section chunks, semantic",
         f"{_g(r, 'semantic_section_hit1')} / {_g(r, 'semantic_section_hit3')}" if r else PENDING),
        ("D", "Retrieval hit@1 / hit@3: fixed-size chunks, semantic", f"{_g(r, 'semantic_fixed_hit1')} / {_g(r, 'semantic_fixed_hit3')}" if r else PENDING),
        ("D", "Retrieval hit@1 / hit@3: keyword baseline", f"{_g(r, 'keyword_hit1')} / {_g(r, 'keyword_hit3')}" if r else PENDING),
        ("D", "MIN_SCORE; in-scope correct; out-of-scope refused",
         f"{_g(r, 'min_score')}; {_g(r, 'in_scope_correct')} of 12; {_g(r, 'oos_refused')} of 3" if r else PENDING),
        ("E", "Agent scenarios matching the expected result", f"{_g(a, 'scenarios_matching')} of {_g(a, 'scenarios_total', default=8)}" if a else PENDING),
        ("E", "Scripted-session memory checks passed", f"{_g(a, 'session_checks_passed')} of {_g(a, 'session_checks_total', default=5)}" if a else PENDING),
        ("F", "predict_one (average) / predict_batch (4,000 orders)",
         f"{_g(f, 'predict_one_ms')} ms per call / {_g(f, 'predict_batch_total_ms')} ms total" if f else PENDING),
    ]
    lines = ["| Part | Measure | Result |", "|---|---|---|"] + [f"| {p} | {x} | {y} |" for p, x, y in rows]
    return "\n".join(lines)


def update_readme(path="README.md", results_path="docs/results.json"):
    res = json.load(open(results_path)) if os.path.exists(results_path) else {}
    s = open(path, encoding="utf-8").read()
    new = f"{START}\n{readme_table(res)}\n{END}"
    s = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: new, s, flags=re.S)
    open(path, "w", encoding="utf-8").write(s)


def main():
    if T.using_standin():
        print("WARNING: stand-in encoder active; reports are redirected to preview/ and must not be submitted.")
    from src import make_api_log, run_agent_report, run_rag_report
    print("RAG report:", run_rag_report.main())
    print("Agent report:", run_agent_report.main())
    print("API log:", make_api_log.main())
    update_readme()
    print("README results table refreshed.")


if __name__ == "__main__":
    main()
