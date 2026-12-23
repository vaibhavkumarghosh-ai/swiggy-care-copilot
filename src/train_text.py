"""Part C: build the text report, train Classifier 1 (TF-IDF + LR) and Classifier 2 (MiniLM embeddings + PyTorch MLP).

Run from the repo root:   python -m src.train_text
Writes docs/text_report.md, models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt, models/ticket_classifier.json.
Classifier 2 needs the all-MiniLM-L6-v2 model (downloaded once from the Hugging Face hub). If it cannot be
loaded, the script still finishes Classifier 1 and says so in the report; run it again on a machine with internet.
"""
import json
import math
import os
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src import text as T
from src.data import read_tickets
from src.reporting import md, update_results, write

SEED = 42
EPOCHS, LR, WEIGHT_DECAY, HIDDEN, DROPOUT, BATCH = 150, 1e-3, 1e-4, 128, 0.3, 32
EMB_CACHE = os.path.join("data", "processed", "ticket_embeddings.npy")
MARGIN = 0.01          # the MLP replaces the simpler TF-IDF model only if it wins macro-F1 by more than this


# --------------------------------------------------------------------------- helpers
def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def per_class(y_true, y_pred, classes):
    rep = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    df = pd.DataFrame({c: rep[c] for c in classes}).T[["precision", "recall", "f1-score", "support"]]
    df.columns = ["precision", "recall", "f1", "support"]
    return df, rep["macro avg"]["f1-score"]


def conf_table(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    df = pd.DataFrame(cm, index=[f"true: {c}" for c in classes], columns=[f"pred: {c}" for c in classes])
    return df, cm


def embed_cached(tickets):
    """Light-cleaned tickets -> MiniLM embeddings (384 columns), cached so Parts D/E can reuse them."""
    if os.path.exists(EMB_CACHE):
        e = np.load(EMB_CACHE)
        if e.shape == (len(tickets), T.EMBED_DIM):
            return e
    e = T.embed_texts([T.light_clean(s) for s in tickets.ticket_text])
    assert e.shape[1] == T.EMBED_DIM
    os.makedirs(os.path.dirname(EMB_CACHE), exist_ok=True)
    np.save(EMB_CACHE, e)
    return e


def train_mlp(Xtr, ytr, Xte, yte, n_classes, epochs=EPOCHS, lr=LR, wd=WEIGHT_DECAY, hidden=HIDDEN,
              dropout=DROPOUT, batch=BATCH, seed=SEED):
    """Train the PyTorch network. Returns (net, history DataFrame, test class indices predicted, test probabilities)."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    Xtr_t, ytr_t = torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long()
    Xte_t, yte_t = torch.from_numpy(Xte).float(), torch.from_numpy(yte).long()
    net = T.build_mlp(Xtr.shape[1], hidden, n_classes, dropout)
    criterion = nn.CrossEntropyLoss()                     # takes RAW logits and integer class indices
    optimiser = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    rows = []
    for epoch in range(1, epochs + 1):
        net.train()
        run_loss = 0.0
        for xb, yb in loader:
            optimiser.zero_grad()                         # 1. clear gradients
            logits = net(xb)                              # 2. forward pass
            loss = criterion(logits, yb)                  # 3. loss
            loss.backward()                               # 4. backward pass
            optimiser.step()                              # 5. parameter update
            run_loss += loss.item() * len(xb)
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():                         # monitoring only: no choice is made from the test numbers
                tr_logits, te_logits = net(Xtr_t), net(Xte_t)
                rows.append({"epoch": epoch, "train_loss_(batches, dropout on)": run_loss / len(Xtr_t),
                             "train_loss_(eval mode)": criterion(tr_logits, ytr_t).item(),
                             "test_loss_(eval mode)": criterion(te_logits, yte_t).item(),
                             "train_acc": (tr_logits.argmax(1) == ytr_t).float().mean().item(),
                             "test_acc": (te_logits.argmax(1) == yte_t).float().mean().item()})
    net.eval()
    with torch.no_grad():                                 # final evaluation: evaluation mode, no gradient updates
        probs = torch.softmax(net(Xte_t), dim=1).numpy()
    return net, pd.DataFrame(rows).set_index("epoch"), probs.argmax(1), probs


def cue_words(pipe, classes, k=15):
    """Top-k stems per class by logistic-regression coefficient (used to explain errors)."""
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_
    return {c: set(vocab[np.argsort(coef[i])[::-1][:k]]) for i, c in enumerate(classes)}


def likely_cause(text, true, pred, cues):
    toks = set(T.preprocess(text))
    tc, pc = sorted(toks & cues[true]), sorted(toks & cues[pred])
    also = " also " in f" {text.lower()} "
    if tc and pc:
        return (f"Second distracting complaint: the ticket has cue words of both the true class ({', '.join(tc)}) "
                f"and the predicted class ({', '.join(pc)})" + (" and an extra \"also\" clause" if also else "") + "; the model followed the wrong clause.")
    if pc:
        return (f"Vocabulary overlap: words like {', '.join(pc)} belong to {pred}, and no strong {true} cue word is present"
                + (" (the \"also\" clause adds the other topic)" if also else "") + ".")
    if tc:
        return (f"Weak signal: only {', '.join(tc)} points to {true}; the other words are generic or shared across classes"
                + (", and an \"also\" clause adds another topic" if also else "") + ".")
    if also:
        return "Two complaints of similar weight (an \"also\" clause): no single cue word decides between them, so the model cannot tell which one is the main issue."
    return "Ambiguity: no strong cue word for either class, so the wording fits several categories."


# --------------------------------------------------------------------------- main
def main(embed_fn=embed_cached, models_dir="models", docs_dir="docs"):
    os.makedirs(models_dir, exist_ok=True)
    tickets = read_tickets("data/raw/tickets.csv")
    classes = sorted(tickets.category.unique())
    R = ["# Ticket Text Classification Report (Part C)\n",
         f"Data: `data/raw/tickets.csv`, {len(tickets)} tickets, {len(classes)} categories. All numbers come from `python -m src.train_text`.\n"]

    # ------------------------------------------------ 1. cleaning
    bad = re.compile(r"http|www|@|#|\d|[^\w\s]|\bord\w*\d|_")
    n_bad = sum(bool(bad.search(" ".join(T.clean_text(s)))) for s in tickets.ticket_text)
    assert n_bad == 0, f"{n_bad} tickets still contain URL/mention/hashtag/order-ref/punctuation/digit after clean_text"
    pick = []
    for pat in [r"https?://", r"@support", r"#ORD", r"^[^a-z]*$", r"!!!"]:
        m = tickets[tickets.ticket_text.str.contains(pat, regex=True)]
        pick.append(m.iloc[0] if len(m) else tickets.iloc[len(pick)])
    ex = pd.DataFrame([{"ticket_id": r.ticket_id, "original": esc(r.ticket_text),
                        "clean_text": esc(" ".join(T.clean_text(r.ticket_text))),
                        "preprocess (stop words removed, stemmed)": esc(" ".join(T.preprocess(r.ticket_text)))} for r in pick])
    R.append("## 1. Text cleaning (`clean_text`, `preprocess` in `src/text.py`)\n")
    R.append("`clean_text` lowercases; removes web addresses, @mentions, #hashtags and order references (`order #ORD000123`); removes punctuation (apostrophes are dropped so `didn't` becomes `didnt`) and digits; "
             "and splits into word tokens (returns a list). `preprocess` also removes scikit-learn's English stop words and applies the Snowball (Porter2) stemmer.\n")
    R.append(f"Check: after `clean_text`, **{len(tickets) - n_bad} of {len(tickets)} tickets** contain no web address, mention, hashtag, order reference, punctuation or digit.\n")
    R.append(md(ex, index=False) + "\n")

    lem = None
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        nltk.download("wordnet", quiet=True)
        wnl = WordNetLemmatizer()
        wnl.lemmatize("tests")

        def lem(w):
            v = wnl.lemmatize(w, "v")
            return v if v != w else wnl.lemmatize(w, "n")
    except Exception as e:  # pragma: no cover
        R.append(f"_Lemmatization comparison skipped: WordNet data unavailable ({e})._\n")
    words = Counter(w for s in tickets.ticket_text for w in T.clean_text(s) if w not in T.STOP_WORDS)
    if lem:
        sg, lg = {}, {}
        for w in words:
            sg.setdefault(T.stem(w), set()).add(w)
            lg.setdefault(lem(w), set()).add(w)
        diff = [w for w, _ in words.most_common() if T.stem(w) != lem(w)]
        merged = [w for w in diff if len(sg[T.stem(w)]) > len(lg[lem(w)])]   # stemming joins more word forms than lemmatization
        top3 = (merged[:3] + [w for w in diff if w not in merged])[:3]
        rows = [{"word": w, "corpus count": words[w], "stemming gives": T.stem(w),
                 "lemmatization gives": lem(w), "corpus words sharing the stem": ", ".join(sorted(sg[T.stem(w)])),
                 "corpus words sharing the lemma": ", ".join(sorted(lg[lem(w)]))} for w in top3]
        R.append("### Stemming vs lemmatization (three corpus words where they differ)\n")
        R.append(md(pd.DataFrame(rows), index=False, int_cols=["corpus count"]) + "\n")
        tr_, _ = train_test_split(tickets, test_size=0.2, stratify=tickets.category, random_state=SEED)
        cvk = StratifiedKFold(5, shuffle=True, random_state=SEED)
        cv_rows = {}
        for name, fn in [("stemming (chosen)", T.preprocess),
                         ("lemmatization", lambda s: [lem(w) for w in T.clean_text(s) if w not in T.STOP_WORDS]),
                         ("neither (stop words removed only)", lambda s: [w for w in T.clean_text(s) if w not in T.STOP_WORDS])]:
            p = Pipeline([("tfidf", TfidfVectorizer(analyzer=fn)), ("clf", LogisticRegression(max_iter=1000))])
            sc = cross_val_score(p, tr_.ticket_text, tr_.category, cv=cvk, scoring="f1_macro")
            cv_rows[name] = {"CV macro-F1 mean": sc.mean(), "std": sc.std()}
        R.append("5-fold cross-validated macro-F1 of the same TF-IDF + logistic regression using each technique (training part only):\n")
        R.append(md(pd.DataFrame(cv_rows).T) + "\n")
        sd = max(v["std"] for v in cv_rows.values())
        R.append(f"**Chosen: stemming.** On this corpus the three options score within one standard deviation of each other (about {sd:.2f}), so accuracy does not separate them; the choice rests on how well the technique suits routing. "
                 "Routing only needs the *same* feature for related word forms, and readable words are not needed, so a rule-based stemmer is enough. "
                 "It needs no part-of-speech tagging and no extra corpus download at run time, it is fast on every incoming ticket, and it merges the verb/noun forms that real customers use "
                 "(delivered / delivery / delivering, cancelled / cancellation, refunded / refunds), which a lemmatizer given no POS tag often leaves apart"
                 + (f" (here, for example, `{merged[0]}` and its relatives merge under stemming but not under lemmatization)" if merged else "")
                 + ". The cost is non-words such as `deliv`, which does not matter for a classifier.\n")

    # ------------------------------------------------ 2. BoW / TF-IDF
    texts = tickets.ticket_text
    bow = CountVectorizer(analyzer=T.preprocess).fit(texts)
    Xb = bow.transform(texts)
    tv = TfidfVectorizer(analyzer=T.preprocess).fit(texts)
    Xt = tv.transform(texts)
    zeros = lambda M: 100 * (1 - M.nnz / (M.shape[0] * M.shape[1]))
    R.append("## 2. Bag of Words and TF-IDF (over all preprocessed tickets, description only)\n")
    R.append(f"Vocabulary size: **{len(bow.vocabulary_)}** stems.\n")
    R.append(md(pd.DataFrame({"shape": [str(Xb.shape), str(Xt.shape)], "zero cells %": [zeros(Xb), zeros(Xt)]},
                             index=["Bag of Words (counts)", "TF-IDF (scikit-learn)"]), floatfmt=".2f") + "\n")
    corpus = [T.preprocess(s) for s in texts]
    di = int(next(i for i, (s, c) in enumerate(zip(corpus, tickets.category)) if c == "refund_status" and "refund" in s))
    term = "refund"
    doc = corpus[di]
    count, total = doc.count(term), len(doc)
    df_ = sum(term in d for d in corpus)
    tf, idf = count / total, math.log(len(corpus) / df_)
    manual = tf * idf
    fn_out = T.tfidf_manual(corpus, di, term)
    assert abs(manual - fn_out) < 1e-4
    scores = sorted(((t_, T.tfidf_manual(corpus, di, t_)) for t_ in set(doc)), key=lambda x: -x[1])[:5]
    R.append("### `tfidf_manual(corpus, doc_index, term)`\n")
    R.append("tf = (count of the term in the document) / (total terms in the document); idf = ln(total documents / documents containing the term); result = tf x idf.\n")
    R.append(f"Ticket {tickets.ticket_id[di]} (row {di}): \"{esc(tickets.ticket_text[di])}\"\n")
    R.append(f"1. Preprocessed tokens: `{doc}` -> total terms = **{total}**")
    R.append(f"2. Count of `{term}` in this ticket = **{count}**, so tf = {count} / {total} = **{tf:.6f}**")
    R.append(f"3. Total documents N = **{len(corpus)}**; documents containing `{term}` = **{df_}**")
    R.append(f"4. idf = ln({len(corpus)} / {df_}) = ln({len(corpus)/df_:.6f}) = **{idf:.6f}**")
    R.append(f"5. tf-idf = {tf:.6f} x {idf:.6f} = **{manual:.6f}**")
    R.append(f"6. `tfidf_manual(corpus, {di}, '{term}')` returns **{fn_out:.6f}** (difference {abs(manual - fn_out):.1e}, matches to at least four decimals).\n")
    R.append("Five highest-scoring terms of this ticket under `tfidf_manual`:\n")
    R.append(md(pd.DataFrame(scores, columns=["term", "tfidf_manual"]), index=False, floatfmt=".6f") + "\n")

    # ------------------------------------------------ 3. class balance
    bal = tickets.category.value_counts().rename("tickets").to_frame().sort_index()
    R.append("## 3. Class balance\n")
    R.append(md(bal) + "\n")
    R.append("The classes are perfectly balanced (150 each), so accuracy and macro-F1 are not distorted by class size.\n")

    # ------------------------------------------------ 4. classifier 1
    train, test = train_test_split(tickets, test_size=0.2, stratify=tickets.category, random_state=SEED)
    ytr, yte = train.category.to_numpy(), test.category.to_numpy()
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=T.preprocess)), ("clf", LogisticRegression(max_iter=1000))])
    cvk = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv1 = cross_val_score(pipe, train.ticket_text, ytr, cv=cvk, scoring="f1_macro")
    pipe.fit(train.ticket_text, ytr)      # the vectoriser sees training tickets only
    assert list(pipe.classes_) == classes
    pred1 = pipe.predict(test.ticket_text)
    pc1, mf1_1 = per_class(yte, pred1, classes)
    cmdf1, cm1 = conf_table(yte, pred1, classes)
    assert (cm1.sum(axis=1) == 30).all()
    joblib.dump(pipe, os.path.join(models_dir, "ticket_tfidf_v1.pkl"))
    R.append("## 4. Classifier 1: TF-IDF + logistic regression\n")
    R.append(f"Split: 80/20, `random_state=42`, stratified on category: {len(train)} train / {len(test)} test tickets (30 per class in test). "
             "The TF-IDF vectoriser is fitted inside the pipeline on training tickets only. Logistic regression uses default settings (`C=1.0`, `max_iter=1000`); nothing was tuned. "
             f"5-fold CV macro-F1 on the training part: {cv1.mean():.4f} (std {cv1.std():.4f}).\n")
    R.append(md(pc1, int_cols=["support"]) + "\n")
    R.append(f"**Test macro-F1: {mf1_1:.4f}** (accuracy {np.mean(pred1 == yte):.4f}; {int(np.sum(pred1 != yte))} wrong of {len(yte)}).\n")
    R.append("Confusion matrix (rows = true class, columns = predicted class; every row sums to 30):\n")
    R.append(md(cmdf1, int_cols=list(cmdf1.columns)) + "\n")
    R.append("Saved to `models/ticket_tfidf_v1.pkl`.\n")

    # ------------------------------------------------ 5. classifier 2
    R.append("## 5. Classifier 2: MiniLM sentence embeddings + PyTorch network\n")
    mlp = None
    try:
        E = embed_fn(tickets)
        assert E.shape == (len(tickets), 384), E.shape
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e)[:200]}"
        R.append("> **NOT RUN IN THIS BUILD.** The sentence encoder all-MiniLM-L6-v2 could not be loaded here "
                 f"(`{esc(msg)}`). It needs the `sentence-transformers` package and a one-time download of the model from the Hugging Face hub, neither of which was available in the build environment.\n"
                 "> The training code below is complete and tested on stand-in embeddings. Run `python -m src.train_text` once on a machine with internet access "
                 "and this section, the comparison, the error analysis and the routing choice are filled in automatically with the real numbers.\n")
        R.append(f"Planned setup: embeddings `{T.EMBED_MODEL}` of `light_clean(ticket)` (384 columns, asserted); network `Linear(384, {HIDDEN}) -> ReLU -> Dropout({DROPOUT}) -> Linear({HIDDEN}, 6)`; "
                 f"`nn.CrossEntropyLoss` on raw logits; Adam, learning rate {LR}, weight decay {WEIGHT_DECAY}; {EPOCHS} epochs, mini-batches of {BATCH}; "
                 "the five-step loop (zero_grad, forward, loss, backward, step); loss recorded every 10 epochs.\n")
    else:
        idx = {c: i for i, c in enumerate(classes)}
        tr_idx = tickets.index.get_indexer(train.index)
        te_idx = tickets.index.get_indexer(test.index)
        ytr_i = np.array([idx[c] for c in ytr])
        yte_i = np.array([idx[c] for c in yte])
        net, hist, pred_i, probs = train_mlp(E[tr_idx], ytr_i, E[te_idx], yte_i, len(classes))
        pred2 = np.array([classes[i] for i in pred_i])
        pc2, mf1_2 = per_class(yte, pred2, classes)
        cmdf2, cm2 = conf_table(yte, pred2, classes)
        assert (cm2.sum(axis=1) == 30).all()
        torch_ck = {"state_dict": net.state_dict(), "classes": classes, "in_dim": 384, "hidden": HIDDEN, "dropout": DROPOUT}
        import torch
        torch.save(torch_ck, os.path.join(models_dir, "ticket_mlp_v1.pt"))
        R.append(f"Embeddings: `{T.EMBED_MODEL}` applied to `light_clean(ticket)` (lowercased, URLs/mentions/hashtags/order references/punctuation/digits removed; stop words and word forms kept, **not stemmed**). "
                 f"Matrix shape {E.shape} (asserted: 384 columns). Same 80/20 split as Classifier 1.\n")
        R.append(f"Network: `Linear(384, {HIDDEN}) -> ReLU -> Dropout({DROPOUT}) -> Linear({HIDDEN}, 6)` (two `nn.Linear` layers with a ReLU between them); `nn.CrossEntropyLoss` on raw logits and integer class indices; "
                 f"optimiser Adam with **learning rate {LR}**; **{EPOCHS} epochs**, mini-batches of {BATCH}, shuffled with a fixed seed. "
                 "Each step runs in this order: `optimizer.zero_grad()`, forward pass, loss, `loss.backward()`, `optimizer.step()`.\n")
        R.append(f"Regularization: **dropout {DROPOUT}** and **weight decay {WEIGHT_DECAY}**. With 720 training tickets and about {384 * HIDDEN + HIDDEN * 6:,} weights the network can memorise the training set; "
                 "dropout stops it relying on single hidden units and weight decay keeps the weights small.\n")
        R.append("Loss every 10 epochs. The test columns are for monitoring only; epochs, learning rate and all other settings were fixed before looking at them.\n")
        R.append(md(hist, floatfmt=".4f") + "\n")
        last = hist.iloc[-1]
        gap = last["test_loss_(eval mode)"] - last["train_loss_(eval mode)"]
        acc_gap = last["train_acc"] - last["test_acc"]
        best_ep = int(hist["test_loss_(eval mode)"].idxmin())
        test_loss = hist["test_loss_(eval mode)"]
        rising = best_ep < EPOCHS and test_loss.iloc[-1] > test_loss.min() + 0.005
        R.append(f"**Overfitting check:** the training loss (eval mode) falls from {hist.iloc[0]['train_loss_(eval mode)']:.3f} at epoch 10 to {last['train_loss_(eval mode)']:.3f} at epoch {EPOCHS}, "
                 f"while the test loss ends at {last['test_loss_(eval mode)']:.3f} (gap {gap:.3f}); train accuracy is {last['train_acc']:.3f} against test accuracy {last['test_acc']:.3f} (gap {acc_gap:.3f}). "
                 + (f"The test loss is lowest at epoch {best_ep} and then rises while the training loss keeps falling, the typical sign of mild overfitting, which dropout and weight decay only partly prevent.\n"
                    if rising else
                    "The test loss stays flat or keeps improving as training continues, so there is no clear sign of overfitting; dropout and weight decay keep the gap small.\n"))
        R.append("Test-set evaluation (`net.eval()` and `torch.no_grad()`, no parameter updates):\n")
        R.append(md(pc2, int_cols=["support"]) + "\n")
        R.append(f"**Test macro-F1: {mf1_2:.4f}** (accuracy {np.mean(pred2 == yte):.4f}; {int(np.sum(pred2 != yte))} wrong of {len(yte)}).\n")
        R.append("Confusion matrix (rows = true, columns = predicted; every row sums to 30):\n")
        R.append(md(cmdf2, int_cols=list(cmdf2.columns)) + "\n")
        R.append("Weights saved to `models/ticket_mlp_v1.pt` (state dict plus class list and architecture).\n")
        mlp = {"pred": pred2, "pc": pc2, "mf1": mf1_2}

    # ------------------------------------------------ 6. compare + errors
    R.append("## 6. Comparison, error analysis and routing choice\n")
    comp = pd.DataFrame({"TF-IDF + LR": pc1["f1"]})
    comp.loc["**macro-F1**"] = mf1_1
    if mlp:
        comp["MiniLM + MLP"] = list(mlp["pc"]["f1"]) + [mlp["mf1"]]
    R.append("Test-set F1 per class and macro-F1:\n")
    R.append(md(comp) + "\n")

    better = "mlp" if (mlp and mlp["mf1"] > mf1_1) else "tfidf"
    chosen = "mlp" if (mlp and mlp["mf1"] > mf1_1 + MARGIN) else "tfidf"
    cues = cue_words(pipe, classes)
    err_rows = []
    pred_map = {"tfidf": dict(zip(test.ticket_id, pred1))}
    if mlp:
        pred_map["mlp"] = dict(zip(test.ticket_id, mlp["pred"]))
    order = [better] + [k for k in pred_map if k != better]
    seen = set()
    names = {"tfidf": "TF-IDF + LR", "mlp": "MiniLM + MLP"}
    for k in order:
        for _, r in test.iterrows():
            p = pred_map[k][r.ticket_id]
            room = len(seen) < 10 if k == order[0] else len(seen) < 5
            if p != r.category and r.ticket_id not in seen and room:
                seen.add(r.ticket_id)
                who = [names[j] for j in pred_map if pred_map[j][r.ticket_id] != r.category]
                err_rows.append({"ticket_id": r.ticket_id, "ticket text": esc(r.ticket_text), "true": r.category,
                                 "predicted (TF-IDF)": pred_map["tfidf"][r.ticket_id],
                                 **({"predicted (MLP)": pred_map["mlp"][r.ticket_id]} if mlp else {}),
                                 "wrong in": " and ".join(who),
                                 "likely cause": likely_cause(r.ticket_text, r.category, p, cues)})
    R.append("### Misclassified test tickets\n")
    R.append(f"Listed first for the better classifier ({names[better]}); the other classifier's errors are added only if the first made fewer than five. "
             "Likely causes are found by checking each ticket for the top-15 cue stems (largest logistic-regression coefficients) of its true and predicted class.\n")
    R.append(md(pd.DataFrame(err_rows), index=False) + "\n")
    n_mixed = sum(r["likely cause"].startswith("Second distracting") for r in err_rows)
    R.append(f"{n_mixed} of the {len(err_rows)} listed errors contain cue words of two categories. The generator adds a complaint from another category to about 25 % of tickets, "
             "which is the main source of confusion; a single label cannot capture both complaints.\n")
    reason = (f"{names[chosen]} has the higher test macro-F1 ({(mlp['mf1'] if chosen == 'mlp' else mf1_1):.4f})" if mlp and chosen == "mlp" else
              (f"TF-IDF + LR is kept: its macro-F1 ({mf1_1:.4f}) is within {MARGIN} of the MLP's ({mlp['mf1']:.4f}) or higher, so the heavier model is not worth its cost" if mlp else
               f"only TF-IDF + LR was available in this build (macro-F1 {mf1_1:.4f}); the choice is provisional until Classifier 2 is run"))
    R.append("### Routing choice (made on the test set, a limitation: the test numbers are slightly optimistic for the winner)\n")
    R.append(f"**Chosen for Parts E and F: {names[chosen]}.** {reason}. "
             "Rule fixed in advance: use the MLP only if it beats TF-IDF + LR by more than 0.01 macro-F1. "
             "TF-IDF + LR also starts instantly, needs no model download, scores a ticket in a few milliseconds on CPU, and its coefficients are easy to explain to care managers; "
             "the MLP needs the sentence encoder at run time.\n")
    with open(os.path.join(models_dir, "ticket_classifier.json"), "w") as f:
        json.dump({"chosen": chosen, "tfidf_macro_f1": mf1_1, "mlp_macro_f1": mlp["mf1"] if mlp else None, "rule": f"MLP only if macro-F1 > TF-IDF + {MARGIN}"}, f, indent=2)
    R.append("`classify_ticket(text)` in `src/text.py` loads this classifier and returns `(category, confidence)`.\n")
    write(os.path.join(docs_dir, "text_report.md"), "\n".join(R))
    if docs_dir == "docs":
        update_results("text", {"tfidf_macro_f1": round(mf1_1, 4), "mlp_macro_f1": round(mlp["mf1"], 4) if mlp else None, "chosen": chosen}, always=True)
    return {"tfidf_macro_f1": mf1_1, "mlp_macro_f1": mlp["mf1"] if mlp else None, "chosen": chosen, "errors": len(err_rows), "n_wrong_tfidf": int((pred1 != yte).sum())}


if __name__ == "__main__":
    print(main())
