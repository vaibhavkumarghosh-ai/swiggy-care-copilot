"""Acceptance checks for Part C. Run from repo root: python -m tests.check_part_c"""
import math
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from src.data import read_tickets
from src.text import classify_ticket, clean_text, preprocess, tfidf_manual

tk = read_tickets("data/raw/tickets.csv")
bad = re.compile(r"http|www|@|#|\d|[^\w\s]|\bord\w*\d|_")
assert all(not bad.search(" ".join(clean_text(s))) for s in tk.ticket_text)
assert all(isinstance(clean_text(s), list) for s in tk.ticket_text[:5])
print("clean_text: no URL, mention, hashtag, order ref, punctuation or digit in all", len(tk), "tickets")

# tfidf_manual follows the stated formulas (toy corpus worked by hand)
corpus = ["refund refund late", "late order", "order order order"]
assert abs(tfidf_manual(corpus, 0, "refund") - (2 / 3) * math.log(3 / 1)) < 1e-12
assert abs(tfidf_manual(corpus, 0, "late") - (1 / 3) * math.log(3 / 2)) < 1e-12
assert tfidf_manual(corpus, 2, "order") == (3 / 3) * math.log(3 / 2)
assert tfidf_manual(corpus, 0, "missing") == 0.0
print("tfidf_manual matches the hand-worked formulas")

pipe = joblib.load("models/ticket_tfidf_v1.pkl")
tr, te = train_test_split(tk, test_size=0.2, stratify=tk.category, random_state=42)
pred = pipe.predict(te.ticket_text)
mf1 = f1_score(te.category, pred, average="macro")
cm = confusion_matrix(te.category, pred, labels=sorted(tk.category.unique()))
assert mf1 >= 0.85 and (cm.sum(axis=1) == 30).all() and cm.shape == (6, 6)
print(f"Classifier 1: test macro-F1 {mf1:.4f} (>= 0.85), confusion rows sum to 30 per class")

cat, conf = classify_ticket("my order has not arrived and it is late")
assert cat == "late_delivery", cat
print("classify_ticket(...) ->", cat, round(conf, 3))
for s in ["The app keeps crashing", "I was charged twice but payment failed", "Cold and stale food, awful"]:
    print("  ", s, "->", classify_ticket(s))
print("Part C checks passed")
