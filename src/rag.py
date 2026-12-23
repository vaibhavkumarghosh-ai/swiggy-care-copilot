"""Part D: chunking, cosine similarity, a plain-file vector store, retrieval and a keyword baseline."""
import json
import os
import re

import numpy as np

from src import text as T

POLICY_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.jsonl")
_SECTION = re.compile(r"^## (P\d{2}) - (.+)$", re.M)

# 12 labelled in-scope questions from the brief and 3 out-of-scope questions
EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OOS_QUESTIONS = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                 "How do I invest in mutual funds?"]


# ------------------------------------------------------------------ chunking
def load_policy_text(path=POLICY_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text=None):
    """One chunk per policy section (P01..P12). chunk_id is the policy ID; start/end are character offsets."""
    text = text if text is not None else load_policy_text()
    ms = list(_SECTION.finditer(text))
    chunks = []
    for i, m in enumerate(ms):
        start = m.start()
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        body = text[start:end].strip()
        chunks.append({"chunk_id": m.group(1), "title": m.group(2), "text": body[3:] if body.startswith("## ") else body,
                       "start": start, "end": end})
    return chunks


def fixed_chunks(text=None, size=200):
    """Cut the whole handbook into consecutive pieces of `size` characters (the last one may be shorter)."""
    text = text if text is not None else load_policy_text()
    out = []
    for i, s in enumerate(range(0, len(text), size)):
        e = min(s + size, len(text))
        out.append({"chunk_id": f"F{i:02d}", "text": text[s:e], "start": s, "end": e})
    return out


def overlapping_policies(chunk, sections):
    """Policy IDs whose character span overlaps the chunk's span."""
    return [s["chunk_id"] for s in sections if chunk["start"] < s["end"] and s["start"] < chunk["end"]]


def split_flags(chunk, full_text):
    """(starts_mid_word, ends_mid_word) for a fixed-size chunk."""
    s, e = chunk["start"], chunk["end"]
    starts = s > 0 and full_text[s - 1].isalnum() and full_text[s].isalnum()
    ends = e < len(full_text) and full_text[e - 1].isalnum() and full_text[e].isalnum()
    return starts, ends


# ------------------------------------------------------------------ cosine similarity
def cosine_sim(a, b):
    """cos(a, b) = a . b / (|a| |b|), written with the dot product and magnitudes (0.0 if a vector is all zeros)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.sqrt(np.dot(a, a)), np.sqrt(np.dot(b, b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def verify_cosine(vectors, n_pairs=30, seed=42):
    """Compare cosine_sim with scikit-learn on n_pairs random vector pairs; returns (largest abs difference, n_pairs)."""
    from sklearn.metrics.pairwise import cosine_similarity
    rng = np.random.default_rng(seed)
    vectors = np.asarray(vectors)
    worst = 0.0
    for _ in range(n_pairs):
        i, j = rng.integers(0, len(vectors), 2)
        a, b = vectors[i], vectors[j]
        worst = max(worst, abs(cosine_sim(a, b) - float(cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0])))
    return worst, n_pairs


# ------------------------------------------------------------------ store (plain JSON-lines file) and retrieval
def store_path():
    from src.reporting import report_path
    return report_path(STORE_PATH)


def build_store(chunks, path=None):
    """Embed chunks (384 columns, asserted) and return entries {chunk_id, text, vector, encoder}; write them to `path` if given."""
    vecs = T.embed_texts([c["text"] for c in chunks])
    assert vecs.shape == (len(chunks), 384), vecs.shape
    entries = [{"chunk_id": c["chunk_id"], "text": c["text"], "vector": [float(x) for x in v], "encoder": T.encoder_name()}
               for c, v in zip(chunks, vecs)]
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")
    return entries


def load_store(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_STORES = {}


def get_store(kind="section"):
    """The section store (persisted to data/processed/policy_store.jsonl) or the fixed-size store (in memory)."""
    if kind in _STORES:
        return _STORES[kind]
    if kind == "fixed":
        _STORES[kind] = build_store(fixed_chunks())
        return _STORES[kind]
    path, chunks = store_path(), section_chunks()
    if os.path.exists(path):
        st = load_store(path)
        if [e["chunk_id"] for e in st] == [c["chunk_id"] for c in chunks] \
                and [e["text"] for e in st] == [c["text"] for c in chunks] and st[0]["encoder"] == T.encoder_name():
            _STORES[kind] = st
            return st
    _STORES[kind] = build_store(chunks, path)     # (re)build when missing, stale, or made by another encoder
    return _STORES[kind]


def retrieve(query, k=3, store=None):
    """Top-k chunks for a query by cosine similarity, highest first: [{chunk_id, text, score}, ...].

    store: None (section store), "fixed", a path to a store file, or a list of store entries.
    """
    if store is None or store == "section":
        entries = get_store("section")
    elif store == "fixed":
        entries = get_store("fixed")
    elif isinstance(store, str):
        entries = load_store(store)
    else:
        entries = store
    q = T.embed_texts([query])[0]
    scored = [(cosine_sim(q, e["vector"]), i) for i, e in enumerate(entries)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [{"chunk_id": entries[i]["chunk_id"], "text": entries[i]["text"], "score": float(s)} for s, i in scored[:k]]


# ------------------------------------------------------------------ keyword baseline
def keyword_retrieve(query, chunks, k=3):
    """Score = number of distinct query words (lowercased, stop words removed) that appear in the chunk.
    Chunks with score 0 are not returned; ties keep handbook order."""
    q = {w for w in T.clean_text(query) if w not in T.STOP_WORDS}
    scored = [(len(q & set(T.clean_text(c["text"]))), i) for i, c in enumerate(chunks)]
    scored = [x for x in scored if x[0] > 0]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [{"chunk_id": chunks[i]["chunk_id"], "text": chunks[i]["text"], "score": float(s)} for s, i in scored[:k]]


def shared_words(query, text):
    q = {w for w in T.clean_text(query) if w not in T.STOP_WORDS}
    return sorted(q & set(T.clean_text(text)))
