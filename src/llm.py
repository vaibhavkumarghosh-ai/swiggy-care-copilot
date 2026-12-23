"""Part D: prompt builder, deterministic mock LLM (no network, no API key) and the RAG answer function."""
import json
import os
import re

from src import rag

PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
CONFIG_PATH = os.path.join("data", "processed", "rag_config.json")
NO_POLICY = "No policy found for this question."
INSUFFICIENT_MARK = "CONTEXT_STATUS: INSUFFICIENT"
MAX_ANSWER_WORDS = 80
DEFAULT_MIN_SCORE = 0.30     # used only until `python -m src.run_rag_report` calibrates and saves the real value


def _load_min_score():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            return float(json.load(f)["min_score"])
    return DEFAULT_MIN_SCORE


# Minimum top-1 cosine score for the retrieved context to count as sufficient (chosen from evidence, see docs/rag_report.md).
MIN_SCORE = _load_min_score()


def _flat(text):
    return " ".join(str(text).split())          # one line: no newline can start a fake "## " section


def _tag(chunk):
    return chunk.get("tag") or chunk["chunk_id"]


def _context_line(chunk):
    text = chunk["text"]
    if re.match(r"P\d{2} - ", text):             # policy chunk: drop the "P05 - Title" heading line, the tag already carries the ID
        text = text.split("\n", 1)[1] if "\n" in text else text
    return f"[{_tag(chunk)}] {_flat(text)}"


def build_prompt(query, chunks, history, sufficient=True, facts=None, recalled=None):
    """One string with the sections Goal, Context, (History), Constraint, Format and Example.

    chunks: list of {chunk_id or tag, text}; each is printed with its source tag ([P05], [MEMORY], ...).
    history: recent turns [{role, text}]; facts: key-facts dict; recalled: [{turn, text, score}] from vector memory.
    """
    with open(PROMPT_PATH, encoding="utf-8") as f:
        template = f.read()
    context = "\n".join(_context_line(c) for c in chunks) if (sufficient and chunks) else INSUFFICIENT_MARK
    lines = []
    if facts:
        lines.append("Key facts: " + "; ".join(f"{k}={v}" for k, v in facts.items()))
    if history:
        lines.append("Recent conversation:")
        lines += [f"{t['role']}: {_flat(t['text'])}" for t in history]
    if recalled:
        lines.append("Recalled earlier turns:")
        lines += [f"(turn {r['turn']}, similarity {r['score']:.2f}) {_flat(r['text'])}" for r in recalled]
    prompt = template.replace("{{QUESTION}}", _flat(query)).replace("{{CONTEXT}}", context)
    return prompt.replace("{{HISTORY}}", "\n".join(lines) if lines else "(none)")


def _first_words(text, limit):
    """At most `limit` words, ending at a sentence boundary when possible."""
    if len(text.split()) <= limit:
        return text
    out, n = [], 0
    for sent in re.split(r"(?<=[.!?])\s+", text):
        w = len(sent.split())
        if n + w > limit:
            break
        out.append(sent)
        n += w
    return " ".join(out) if out else " ".join(text.split()[:limit])


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: reads only the Context section of the prompt.

    - context marked insufficient (or empty) -> exactly "No policy found for this question."
    - otherwise the answer is the text of the FIRST context chunk (cut to the word limit) followed by that chunk's tag, e.g. "... [P05]".
    """
    m = re.search(r"^## Context\n(.*?)(?=^## |\Z)", prompt, re.S | re.M)
    if not m:
        return NO_POLICY
    ctx = m.group(1).strip()
    if ctx.startswith(INSUFFICIENT_MARK):
        return NO_POLICY
    first = re.search(r"^\[([^\]\n]+)\] (.+)$", ctx, re.M)
    if not first:
        return NO_POLICY
    tag, text = first.group(1), first.group(2).strip()
    return f"{_first_words(text, MAX_ANSWER_WORDS - 5)} [{tag}]"


def answer_with_details(query):
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt, call the mock LLM. Returns a dict."""
    chunks = rag.retrieve(query, k=3)
    top = chunks[0]
    ok = top["score"] >= MIN_SCORE
    prompt = build_prompt(query, chunks if ok else [], [], sufficient=ok)
    return {"answer": mock_llm(prompt), "top_chunk_id": top["chunk_id"], "top_score": top["score"],
            "sufficient": ok, "chunks": chunks, "prompt": prompt}


def answer(query):
    """Grounded answer string for a policy question (or exactly "No policy found for this question.")."""
    return answer_with_details(query)["answer"]
