"""Smoke test of the Classifier-2 code path (PyTorch loop, saving, loading, classify_ticket) WITHOUT the real MiniLM model.

Stand-in embeddings: each word gets a fixed random 384-d vector (seeded by its CRC32); a text is the normalised sum.
They are NOT real sentence embeddings, so the scores printed here mean nothing for the report; the test only proves the
code runs and behaves (shapes, five-step loop, eval mode, save/load, routing).
Run from repo root:  python -m tests.smoke_mlp   (needs torch)
"""
import json
import os
import tempfile
import zlib

import numpy as np

from src import text as T
from src import train_text as TT


def _vec(word):
    return np.random.default_rng(zlib.crc32(word.encode())).standard_normal(384)


def fake_embed(texts):
    out = np.stack([sum((_vec(w) for w in str(t).split()), np.zeros(384)) for t in texts]).astype(np.float32)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    assert out.shape[1] == 384
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        models, docs = os.path.join(tmp, "models"), os.path.join(tmp, "docs")
        os.makedirs(docs)
        res = TT.main(embed_fn=lambda tk: fake_embed([T.light_clean(s) for s in tk.ticket_text]), models_dir=models, docs_dir=docs)
        print("main() result:", res)
        for f in ["ticket_tfidf_v1.pkl", "ticket_mlp_v1.pt", "ticket_classifier.json"]:
            assert os.path.exists(os.path.join(models, f)), f
        rep = open(os.path.join(docs, "text_report.md")).read()
        assert "NOT RUN IN THIS BUILD" not in rep and "Overfitting check" in rep
        n_points = rep.split("Loss every 10 epochs")[1].split("**Overfitting")[0].count("\n|") - 2
        print("loss-table rows:", n_points)
        assert n_points >= 10

        # classify_ticket through BOTH classifier choices (embedding step replaced by the stand-in)
        T.TFIDF_PATH, T.MLP_PATH, T.CHOICE_PATH = (os.path.join(models, n) for n in ["ticket_tfidf_v1.pkl", "ticket_mlp_v1.pt", "ticket_classifier.json"])
        T.embed_texts = fake_embed
        q = "my order has not arrived and it is late"
        for kind in ["tfidf", "mlp"]:
            json.dump({"chosen": kind}, open(T.CHOICE_PATH, "w"))
            T._LOADED.clear()
            print(kind, "->", T.classify_ticket(q))
        # the real routing check for the committed TF-IDF model is in tests/check_part_c.py
    print("smoke test OK")
