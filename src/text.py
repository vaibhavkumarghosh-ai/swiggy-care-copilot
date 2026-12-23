"""Part C: ticket text cleaning, TF-IDF helper, sentence embeddings and ticket classification.

Public functions (all importable): clean_text, preprocess, tfidf_manual, light_clean,
embed_texts, build_mlp, classify_ticket.
"""
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache

import joblib
import numpy as np
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TFIDF_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_PATH = os.path.join("models", "ticket_mlp_v1.pt")
CHOICE_PATH = os.path.join("models", "ticket_classifier.json")
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

# ----------------------------------------------------------------------------- cleaning
_URL = re.compile(r"(?:https?://|www\.)\S+")
_ORDER_REF = re.compile(r"\border\s*#\s*ord\d+|\bord\d{3,}\b")   # "order #ord000123" or a bare "ord000123"
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_APOSTROPHE = re.compile(r"['\u2019]")
_NON_LETTER = re.compile(r"[^a-z\s]")      # punctuation, digits, symbols, emoji -> space

_STEMMER = SnowballStemmer("english")
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)


def clean_text(s):
    """Lowercase, strip URLs / @mentions / #hashtags / order references, strip punctuation and digits, tokenise.

    Returns a list of word tokens (stop words are still there; see preprocess).
    """
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _APOSTROPHE.sub("", s)          # didn't -> didnt (one token, not "didn" + "t")
    s = _NON_LETTER.sub(" ", s)         # also removes digits
    return s.split()


@lru_cache(maxsize=None)
def stem(word):
    return _STEMMER.stem(word)


def preprocess(s):
    """clean_text + stop-word removal + Snowball (Porter2) stemming. Returns a list of stems."""
    return [stem(w) for w in clean_text(s) if w not in STOP_WORDS]


def light_clean(s):
    """Light cleaning for sentence embeddings: clean_text joined by spaces (stop words and word forms kept)."""
    return " ".join(clean_text(s))


# ----------------------------------------------------------------------------- tf-idf by hand
def _tokens(doc):
    return doc.split() if isinstance(doc, str) else list(doc)


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in corpus[doc_index].

    tf  = (count of term in the document) / (total terms in the document)
    idf = ln(total documents / documents containing the term)
    Each document is a string of space-separated tokens or a list of tokens.
    Returns 0.0 if the term is not in the corpus (idf undefined) or the document is empty.
    """
    docs = [_tokens(d) for d in corpus]
    doc = docs[doc_index]
    if not doc:
        return 0.0
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    tf = doc.count(term) / len(doc)
    idf = math.log(len(docs) / df)
    return tf * idf


# ----------------------------------------------------------------------------- sentence embeddings
_ENCODER = {}
STANDIN_ENV = "CARE_ENCODER"          # set CARE_ENCODER=standin ONLY to test code offline (never for reports)


def using_standin():
    return os.environ.get(STANDIN_ENV, "").lower() == "standin"


def encoder_name():
    """Name of the encoder in use; reports print it so a stand-in can never pass for the real model."""
    return "STAND-IN (offline test only, NOT all-MiniLM-L6-v2)" if using_standin() else EMBED_MODEL


def _standin_embed(texts):
    """Deterministic offline stand-in: each word gets a fixed random vector (seeded by CRC32); a text is the
    normalised sum. It only lets the code run without the real model. Its scores are NOT meaningful."""
    import zlib
    out = []
    for t in texts:
        v = np.zeros(EMBED_DIM)
        for w in clean_text(t):
            if w in STOP_WORDS:
                continue
            v += np.random.default_rng(zlib.crc32(stem(w).encode())).standard_normal(EMBED_DIM)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.array(out, dtype=np.float32)


def embed_texts(texts, batch_size=64):
    """Encode texts with all-MiniLM-L6-v2 -> float32 array (n, 384). Reused by Parts D and E.

    The model is downloaded once from the Hugging Face hub, cached, then run locally on CPU.
    """
    texts = list(texts)
    if using_standin():
        emb = _standin_embed(texts)
    else:
        if "m" not in _ENCODER:
            from sentence_transformers import SentenceTransformer
            _ENCODER["m"] = SentenceTransformer(EMBED_MODEL, device="cpu")
        emb = _ENCODER["m"].encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
    assert emb.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {emb.shape[1]}"
    return emb.astype(np.float32)


def build_mlp(in_dim=EMBED_DIM, hidden=128, n_classes=6, dropout=0.3):
    """The Classifier-2 network: Linear -> ReLU -> Dropout -> Linear (raw logits out)."""
    from torch import nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))


# ----------------------------------------------------------------------------- routing
_LOADED = {}


def _load():
    """Load the chosen routing classifier once (choice stored in models/ticket_classifier.json)."""
    if "kind" in _LOADED:
        return _LOADED
    kind = "tfidf"
    if os.path.exists(CHOICE_PATH):
        with open(CHOICE_PATH) as f:
            kind = json.load(f)["chosen"]
    if kind == "mlp":
        import torch
        ck = torch.load(MLP_PATH, map_location="cpu", weights_only=False)
        net = build_mlp(ck["in_dim"], ck["hidden"], len(ck["classes"]), ck["dropout"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        _LOADED.update(kind="mlp", net=net, classes=ck["classes"])
    else:
        pipe = joblib.load(TFIDF_PATH)
        _LOADED.update(kind="tfidf", pipe=pipe, classes=list(pipe.classes_))
    return _LOADED


def classify_ticket(text):
    """Route one ticket: returns (category, confidence) using the classifier chosen in Part C task 6."""
    m = _load()
    if m["kind"] == "mlp":
        import torch
        x = torch.from_numpy(embed_texts([light_clean(text)]))
        with torch.no_grad():
            p = torch.softmax(m["net"](x), dim=1)[0].numpy()
    else:
        p = m["pipe"].predict_proba([text])[0]
    i = int(np.argmax(p))
    return m["classes"][i], float(p[i])
