"""Part E: conversation memory = buffer + key facts + vector memory, with a context-window guard."""
import re

from src import rag
from src import text as T

MAX_CONTEXT_TOKENS = 150          # tokens approximated as whitespace-separated words
_NAME = re.compile(r"(?:\b[Ii] am|\b[Ii]'m|\b[Mm]y name is)\s+([A-Z][a-z]+)")
_CITY = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)")
_ORDER = re.compile(r"\bORD\d{6}\b", re.I)
_RECALL_FILLER = re.compile(r"\b(what did i (ask|say|tell|complain)( you)?( earlier| before| previously)?( about)?|earlier|previously|before that|did i ask)\b", re.I)


def tokens(text):
    return len(str(text).split())


class Memory:
    """buffer: every turn {role, text, turn}; facts: name, city, last order ID; vector: user turns embedded with MiniLM."""

    def __init__(self):
        self.buffer = []          # list of {"role": "user"|"AI", "text": str, "turn": int}
        self.facts = {}           # name, city, last_order_id (read with .get(key, default))
        self.vector = []          # list of {"turn": int, "text": str, "vector": np.ndarray}
        self.turn = 0             # number of user turns so far

    # ---- key facts
    def update_facts(self, text):
        m = _NAME.search(text)
        if m:
            self.facts["name"] = m.group(1)
        m = _CITY.search(text)
        if m:
            self.facts["city"] = m.group(1)
        ids = _ORDER.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1].upper()

    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    # ---- buffer + vector memory
    def add_turn(self, role, text):
        """Store a turn. A user turn also updates key facts and is embedded into vector memory (never deleted)."""
        if role == "user":
            self.turn += 1
            self.update_facts(text)
            self.vector.append({"turn": self.turn, "text": text, "vector": T.embed_texts([T.light_clean(text)])[0]})
        self.buffer.append({"role": role, "text": text, "turn": self.turn})

    def history_for_prompt(self):
        """Most recent turns whose total approximate tokens fit in MAX_CONTEXT_TOKENS (older ones are dropped from this view only)."""
        view, used = [], 0
        for t in reversed(self.buffer):
            n = tokens(t["text"])
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.append(t)
            used += n
        return list(reversed(view))

    def buffer_view_tokens(self):
        return sum(tokens(t["text"]) for t in self.history_for_prompt())

    def dropped_from_view(self):
        return len(self.history_for_prompt()) < len(self.buffer)

    def recall(self, query, k=2):
        """The k most similar past user turns by cosine similarity: [{turn, text, score}], best first."""
        if not self.vector:
            return []
        q = T.embed_texts([T.light_clean(_recall_query(query))])[0]
        scored = sorted(((rag.cosine_sim(q, v["vector"]), -v["turn"], v) for v in self.vector), key=lambda x: (-x[0], x[1]))
        return [{"turn": v["turn"], "text": v["text"], "score": float(s)} for s, _, v in scored[:k]]


def _recall_query(query):
    """Drop memory phrasing ("what did I ask earlier about") so the topic words decide the match; keep the raw query if too little remains."""
    stripped = _RECALL_FILLER.sub(" ", query)
    return stripped if len(T.clean_text(stripped)) >= 2 else query
