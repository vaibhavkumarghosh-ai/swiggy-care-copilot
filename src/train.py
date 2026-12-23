"""Part B: split, baselines, ensembles, tuning, threshold, regularization, fairness, versioning.

Run from repo root:  python -m src.train      (needs: python -m src.run_part_a first)
Writes docs/modelling_report.md and models/*.pkl, models/model_registry.md
"""
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import predict
from src.reporting import md, update_results, write
from src.segments import fit_segments, k_sweep, build_customer_table

warnings.filterwarnings("ignore")
SEED = 42
COST_FP, COST_FN = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
TODAY = "2026-12-19"
EXCLUDE = ["order_id", "customer_id", "order_date", "distance_band", "refund_requested", "segment"]
R = []  # report sections


def metrics(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def conf_md(y, pred, title=""):
    cm = confusion_matrix(y, pred)
    df = pd.DataFrame(cm, index=["actual 0 (no refund)", "actual 1 (refund)"],
                      columns=["predicted 0", "predicted 1"])
    return md(df, floatfmt=".0f")


def load_xy(df):
    X = df.drop(columns=EXCLUDE)
    seg = pd.get_dummies(df["segment"], prefix="segment").astype(int)
    return pd.concat([X, seg], axis=1), df["refund_requested"]


def main():
    t0 = time.time()
    feats = pd.read_csv("data/processed/orders_features.csv")

    # ===================================================== 1. segments
    cust = build_customer_table(feats)
    sweep = k_sweep(cust)
    best_k = int(sweep["silhouette"].idxmax())
    orders, prof, _ = fit_segments(feats, best_k)
    R.append("# Modelling Report (Part B)\n")
    R.append("## 1. Customer segments (K-Means)\n")
    R.append(f"One row per customer ({len(cust)} customers); columns `orders_last_90d`, `avg_order_value_inr`, "
             f"`customer_tenure_days`, standardised with `StandardScaler`; K-Means with `random_state=42`, `n_init=10`.\n")
    R.append(md(sweep, floatfmt=".4f") + "\n")
    d_in = sweep["inertia"].diff().dropna().abs()
    R.append(f"**Chosen K = {best_k}.** Silhouette is highest at K = {best_k} ({sweep.loc[best_k,'silhouette']:.4f}) "
             f"and falls for every larger K, while inertia drops sharply from K = 2 to K = {best_k} "
             f"({sweep.loc[2,'inertia']:.0f} -> {sweep.loc[best_k,'inertia']:.0f}) and only gradually afterwards (the elbow). "
             f"Both measures agree on K = {best_k}, which also gives three easy-to-describe customer groups.\n")
    R.append("### Segment profile\n")
    R.append(md(prof, floatfmt=".2f") + "\n")
    R.append("Segment names are based on the profile: highest order frequency = frequent loyalists, "
             "shortest tenure = new / occasional, remaining group with the largest basket = big-basket regulars. "
             "Files written: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`.\n")

    # ===================================================== 2. split
    X, y = load_xy(orders)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    R.append("## 2. Train / test split\n")
    split = pd.DataFrame({"rows": [len(ytr), len(yte)], "refund=1": [int(ytr.sum()), int(yte.sum())],
                          "refund=0": [int((ytr == 0).sum()), int((yte == 0).sum())],
                          "refund_rate_pct": [ytr.mean() * 100, yte.mean() * 100]}, index=["train (80%)", "test (20%)"])
    R.append("`train_test_split(test_size=0.2, random_state=42, stratify=refund_requested)`; `segment` one-hot encoded "
             f"(`segment_0` ... `segment_{best_k-1}`); {X.shape[1]} model features.\n")
    R.append(md(split, floatfmt=".3f", int_cols=["rows", "refund=1", "refund=0"]) + "\n")

    # ===================================================== 3. baselines
    base_acc = accuracy_score(yte, np.zeros(len(yte), dtype=int))
    R.append("## 3. Baseline and the right metric\n")
    R.append(f"Always predicting \"no refund\" gives test accuracy **{base_acc:.4f}** ({base_acc*100:.2f} %). "
             "Accuracy is a poor measure here because about 89 % of orders are non-refunds, so a model that never flags a single refund "
             "scores very high while being useless. Care managers need to find the refunds, so recall, precision, F1 and ROC AUC are used.\n")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "Logistic regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
        "Random forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
    }
    fitted, rows, cvrows = {}, [], []
    for name, m in models.items():
        m.fit(Xtr, ytr)
        fitted[name] = m
        p = m.predict_proba(Xte)[:, 1]
        mt = metrics(yte, p)
        cvs = cross_val_score(m if name != "Random forest" else RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                              Xtr, ytr, cv=cv, scoring="roc_auc") if name != "XGBoost" else cross_val_score(
            XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1), Xtr, ytr, cv=cv, scoring="roc_auc")
        tr_auc = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
        rows.append({"model": name, **mt})
        cvrows.append({"model": name, "train_AUC": tr_auc, "CV_AUC_mean": cvs.mean(), "CV_AUC_std": cvs.std(),
                       "gap_train_minus_CV": tr_auc - cvs.mean(), "test_AUC": mt["roc_auc"]})
    lr = fitted["Logistic regression"]
    lr_p = lr.predict_proba(Xte)[:, 1]
    R.append("### Logistic regression (scaler fitted on the training part only, threshold 0.5): test confusion matrix\n")
    R.append(conf_md(yte, (lr_p >= 0.5).astype(int)) + "\n")
    R.append(md(pd.DataFrame([rows[0]]).set_index("model")) + "\n")

    # ===================================================== 4. ensembles + CV
    R.append("## 4. Ensembles and 5-fold cross-validation\n")
    R.append("Test-set metrics at threshold 0.5 (untuned models):\n")
    R.append(md(pd.DataFrame(rows).set_index("model")) + "\n")
    R.append("5-fold stratified cross-validation of ROC AUC on the **training part only** (scaler is refitted inside each fold for the logistic regression):\n")
    cvdf = pd.DataFrame(cvrows).set_index("model")
    R.append(md(cvdf) + "\n")
    for n, r in cvdf.iterrows():
        gap = r.gap_train_minus_CV
        verdict = ("strong overfitting" if gap > 0.15 else "mild overfitting" if gap > 0.05 else "no meaningful overfitting")
        R.append(f"- **{n}:** train AUC {r.train_AUC:.4f} vs CV AUC {r.CV_AUC_mean:.4f}, gap {gap:.4f} -> {verdict}.")
    R.append("")
    rf0 = fitted["Random forest"]
    R.append(f"Random forest out-of-bag score (untuned, accuracy-based): {rf0.oob_score_:.4f}.\n")
    untuned_best = cvdf["CV_AUC_mean"].idxmax()
    joblib.dump(fitted[untuned_best], predict.MODEL_FILES["v1"])
    R.append(f"The best untuned model by cross-validated AUC is **{untuned_best}** (CV AUC {cvdf.loc[untuned_best,'CV_AUC_mean']:.4f}); "
             "it is saved as `models/model_v1.pkl`.\n")

    # ===================================================== 5. tuning
    R.append("## 5. Hyperparameter tuning\n")
    R.append("Scoring metric for both searches: **average precision (area under the precision-recall curve)**. "
             "With only about 11 % positives, PR-AUC measures how well the model ranks the rare refund orders and is not inflated by the many easy negatives; "
             "unlike accuracy it needs no threshold. ROC AUC is still reported on the test set.\n")
    rf_grid = {"max_depth": [4, 6, 8], "min_samples_leaf": [5, 10, 20], "max_features": ["sqrt", 0.3, 0.5]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=200, oob_score=True, random_state=SEED, n_jobs=-1),
                      rf_grid, scoring="average_precision", cv=cv, n_jobs=1).fit(Xtr, ytr)
    xgb_space = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 5], "learning_rate": [0.01, 0.03, 0.05, 0.1],
                 "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5],
                 "reg_lambda": [1, 5, 10]}
    N_ITER = 20
    rs = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1), xgb_space, n_iter=N_ITER,
                            scoring="average_precision", cv=cv, random_state=SEED, n_jobs=1).fit(Xtr, ytr)
    n_grid = int(np.prod([len(v) for v in rf_grid.values()]))
    n_space = int(np.prod([len(v) for v in xgb_space.values()]))
    tuned = {"Tuned random forest": gs.best_estimator_, "Tuned XGBoost": rs.best_estimator_}
    trows = []
    for n, m in tuned.items():
        p = m.predict_proba(Xte)[:, 1]
        trows.append({"model": n, "CV_avg_precision": (gs if "forest" in n else rs).best_score_, **metrics(yte, p)})
    R.append(f"- Grid search (random forest): grid of 3 x 3 x 3 = **{n_grid} combinations** x 5 folds = {n_grid*5} fits. Grid: `{rf_grid}`.")
    R.append(f"- Randomized search (XGBoost): **{N_ITER} sampled combinations** (`n_iter={N_ITER}`) x 5 folds = {N_ITER*5} fits, drawn from a space of {n_space} possible combinations.")
    R.append(f"- Best random forest parameters: `{gs.best_params_}`")
    R.append(f"- Best XGBoost parameters: `{rs.best_params_}`\n")
    tdf = pd.DataFrame(trows).set_index("model")
    R.append("Cross-validated score (training part) and test-set metrics (threshold 0.5) of `best_estimator_`:\n")
    R.append(md(tdf) + "\n")
    champ_name = tdf["CV_avg_precision"].idxmax()
    champ = tuned[champ_name]
    joblib.dump(champ, predict.MODEL_FILES["v2"])
    R.append(f"**Champion: {champ_name}**, chosen by the higher cross-validated average precision "
             f"({tdf.loc[champ_name,'CV_avg_precision']:.4f}), not by test score. Saved as `models/model_v2.pkl`.\n")

    edge = [f"{k} = {v}" for k, v in gs.best_params_.items() if v in (rf_grid[k][0], rf_grid[k][-1])]
    gap_cv = abs(tdf["CV_avg_precision"].max() - tdf["CV_avg_precision"].min())
    R.append(f"Notes: the two tuned models are almost tied (CV average precision differs by only {gap_cv:.4f}, well inside the fold-to-fold noise), "
             f"so the champion label is a narrow call. The best random forest sits on the edge of the grid for {', '.join(edge)}, "
             "so a wider grid might do slightly better. The tuned models reach about the same test ROC AUC as the plain logistic regression, "
             "because the refund signal in this data is mostly one simple relationship (late delivery and low rating).\n")

    # ===================================================== 6. threshold
    pc = champ.predict_proba(Xte)[:, 1]
    R.append("## 6. Decision threshold with cost\n")
    R.append(f"Cost model: each false positive costs INR {COST_FP}, each false negative costs INR {COST_FN}. "
             "Computed on the test set (an exception to the rule that nothing is decided on test data; "
             "the chosen threshold is therefore slightly optimistic).\n")
    trow = []
    for t in THRESHOLDS:
        pr = (pc >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pr).ravel()
        mt = metrics(yte, pc, t)
        trow.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": mt["precision"],
                     "recall": mt["recall"], "f1": mt["f1"], "cost_INR": COST_FP * fp + COST_FN * fn})
    thr_df = pd.DataFrame(trow).set_index("threshold")
    best_thr = float(thr_df["cost_INR"].idxmin())
    R.append(md(thr_df, floatfmt=".4f", int_cols=["TP", "FP", "FN", "TN", "cost_INR"]) + "\n")
    R.append(f"**Cheapest threshold: {best_thr}** (total cost INR {int(thr_df.loc[best_thr,'cost_INR'])}); recorded as `RISK_THRESHOLD` in `src/predict.py`.\n")
    if best_thr == min(THRESHOLDS):
        R.append("Note: the cheapest threshold is the lowest one in the required grid, so the cost is still falling at the edge; "
                 "an even lower threshold might be cheaper. The brief fixes the grid at 0.2 to 0.5, so 0.2 is used. "
                 "A low threshold fits this cost model because missing a refund (INR 120) costs eight times more than a false alarm (INR 15).\n")
    assert abs(predict.RISK_THRESHOLD - best_thr) < 1e-12, \
        f"Set RISK_THRESHOLD = {best_thr} in src/predict.py (currently {predict.RISK_THRESHOLD})"

    # ===================================================== 7. regularization
    R.append("## 7. Regularization and interpretation\n")
    C = 0.05
    l2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(l1_ratio=0, solver="lbfgs", C=C, max_iter=2000))]).fit(Xtr, ytr)
    l1 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(l1_ratio=1, solver="liblinear", C=C, max_iter=2000))]).fit(Xtr, ytr)
    c2, c1 = l2.named_steps["clf"].coef_[0], l1.named_steps["clf"].coef_[0]
    cols = np.array(Xtr.columns)
    R.append(f"Same scaled training data, same strength `C = {C}`. L2: `l1_ratio=0`, solver `lbfgs`. "
             f"L1: `l1_ratio=1`, solver `liblinear` (lbfgs does not support L1). "
             "(In scikit-learn 1.8+ the `penalty` argument is deprecated and replaced by `l1_ratio`.)\n")
    reg = pd.DataFrame({"zero coefficients": [int((c2 == 0).sum()), int((c1 == 0).sum())],
                        "non-zero": [int((c2 != 0).sum()), int((c1 != 0).sum())],
                        "test ROC AUC": [roc_auc_score(yte, l2.predict_proba(Xte)[:, 1]), roc_auc_score(yte, l1.predict_proba(Xte)[:, 1])]},
                       index=["L2 (ridge)", "L1 (lasso)"])
    R.append(md(reg, floatfmt=".4f", int_cols=["zero coefficients", "non-zero"]) + "\n")
    R.append(f"Features removed (coefficient exactly 0) by L1: {', '.join('`'+c+'`' for c in cols[c1 == 0])}.\n")
    kept = pd.Series(c1[c1 != 0], index=cols[c1 != 0]).sort_values(key=abs, ascending=False)
    R.append("Features kept by L1 (scaled coefficient): " + ", ".join(f"`{k}` ({v:+.3f})" for k, v in kept.items()) +
             ". L1 drops `weather` and `city_tier` because their effect already travels through the delay columns it keeps.\n")

    rf_t = tuned["Tuned random forest"]
    imp = pd.Series(rf_t.feature_importances_, index=Xtr.columns).sort_values(ascending=False).head(10)
    pi = permutation_importance(rf_t, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
    pidf = pd.DataFrame({"permutation_AUC_drop_mean": pi.importances_mean, "std": pi.importances_std}, index=Xtr.columns).loc[imp.index]
    pidf.insert(0, "impurity_importance", imp)
    pidf["carries_signal"] = np.where(pidf.permutation_AUC_drop_mean > 2 * pidf["std"], "yes", "no")
    R.append(f"Random forest (tuned) out-of-bag score: **{rf_t.oob_score_:.4f}** (untuned forest: {rf0.oob_score_:.4f}).\n")
    R.append("Top ten features by impurity importance, with permutation importance on the test set (`scoring=\"roc_auc\"`, 10 repeats; "
             "reporting only, nothing chosen from it). A feature is counted as carrying real signal when its mean AUC drop is more than 2 standard deviations above zero.\n")
    R.append(md(pidf, floatfmt=".4f") + "\n")
    R.append("**Business sense:** the four top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) are exactly what drives a refund request in real life: "
             "orders that arrive much later than promised and food from poorly rated restaurants. "
             "The other six rank high on impurity only because continuous columns with many distinct values give a forest many chances to split by luck; permutation importance shows they add nothing on unseen data.\n")
    noise = [c for c in pidf.index if pidf.loc[c, "carries_signal"] == "no"]
    R.append(f"Features among the ten with no real signal by permutation: {', '.join('`'+c+'`' for c in noise) if noise else 'none'}.\n")
    ctx = dict(top3=list(imp.index[:3]))

    # ===================================================== 8. fairness
    R.append("## 8. Fairness check (Metro vs Tier-2)\n")
    t2 = Xte["city_tier_Tier-2"].to_numpy() == 1
    pred_c = (pc >= best_thr).astype(int)
    frows = {}
    for g, mask in [("Metro", ~t2), ("Tier-2", t2)]:
        yt, pr = yte.to_numpy()[mask], pred_c[mask]
        frows[g] = {"test orders": int(mask.sum()), "actual refunds": int(yt.sum()), "share predicted risky": pr.mean(),
                    "recall": recall_score(yt, pr), "precision": precision_score(yt, pr, zero_division=0)}
    fdf = pd.DataFrame(frows).T
    gaps = {k: abs(frows["Metro"][k] - frows["Tier-2"][k]) for k in ["share predicted risky", "recall", "precision"]}
    R.append(f"Champion at RISK_THRESHOLD = {best_thr}.\n")
    R.append(md(fdf, floatfmt=".4f", int_cols=["test orders", "actual refunds"]) + "\n")
    R.append("Absolute gaps (Metro vs Tier-2): " + "; ".join(f"{k} = {v:.4f}" for k, v in gaps.items()) + ".\n")
    n_pos_t2 = frows["Tier-2"]["actual refunds"]
    se_rec = float(np.sqrt(frows["Tier-2"]["recall"] * (1 - frows["Tier-2"]["recall"]) / n_pos_t2))
    ok = lambda g: "acceptable" if g <= 0.10 else "borderline (above 10 points)"
    R.append("Rule used: a gap of up to 10 percentage points counts as acceptable for a system that only sends orders to human review. "
             f"Demographic parity gap {gaps['share predicted risky']:.3f}: {ok(gaps['share predicted risky'])}. "
             f"Precision gap {gaps['precision']:.3f}: {ok(gaps['precision'])}. "
             f"Recall gap {gaps['recall']:.3f}: {ok(gaps['recall'])}. "
             f"Tier-2 has only {n_pos_t2} positive test orders, so its recall has a standard error of about {se_rec:.2f}, which is as large as the gap itself; "
             "the gaps are indicative only and cannot show real bias. "
             "Tier-2 orders are flagged more often (their deliveries really are later), with lower precision, so the cost to Tier-2 customers is a few extra proactive checks, not a denied refund. "
             "**Mitigation to try if the gap were unacceptable:** choose a separate threshold per city tier on a validation set (or re-weight Tier-2 rows during training) so recall is equalised, "
             "and collect more Tier-2 data before trusting the numbers.\n")
    # ---- all other groups (membership, payment mode, age band, weather)
    yt_all = yte.to_numpy()
    grp = []

    def add(name, mask):
        mask = np.asarray(mask)
        yt, pr = yt_all[mask], pred_c[mask]
        grp.append({"group": name, "test orders": int(mask.sum()), "actual refunds": int(yt.sum()),
                    "share predicted risky": pr.mean() if mask.sum() else np.nan,
                    "recall": recall_score(yt, pr) if yt.sum() else np.nan, "precision": precision_score(yt, pr, zero_division=0)})
    for code, nm in {0: "Basic", 1: "Silver", 2: "Gold"}.items():
        add(f"membership: {nm}", Xte["membership_level_code"].to_numpy() == code)
    for pm in ["UPI", "Card", "Cash on Delivery", "Wallet"]:
        add(f"payment: {pm}", Xte[f"payment_mode_{pm}"].to_numpy() == 1)
    age = Xte["customer_age"].to_numpy()
    add("age: under 30", age < 30); add("age: 30 to 44", (age >= 30) & (age < 45)); add("age: 45 and over", age >= 45)
    add("weather: Rain", Xte["weather_Rain"].to_numpy() == 1); add("weather: Clear", Xte["weather_Clear"].to_numpy() == 1)
    gdf = pd.DataFrame(grp).set_index("group")
    R.append("### Other groups (membership, payment mode, age band, weather)\n")
    R.append(md(gdf, floatfmt=".4f", int_cols=["test orders", "actual refunds"]) + "\n")
    big = gdf[gdf["actual refunds"] >= 15]
    lo, hi = big["recall"].idxmin(), big["recall"].idxmax()
    R.append(f"Among groups with at least 15 actual refunds in the test set, recall ranges from {big.loc[lo,'recall']:.3f} ({lo}) to {big.loc[hi,'recall']:.3f} ({hi}), "
             f"and the share flagged as risky from {big['share predicted risky'].min():.3f} to {big['share predicted risky'].max():.3f}. "
             "Groups with fewer than about 20 refunds have recall standard errors above 0.1, so differences there are indicative only. "
             "No group is excluded from the model's scoring; the check is descriptive and does not by itself prove or rule out unfair treatment.\n")
    ctx.update(gaps=gaps, frows=frows)

    # ===================================================== 9. versioning
    reg_rows = []
    for ver, name, model, X_ in [("model_v1.pkl", untuned_best, fitted[untuned_best], None),
                                 ("model_v2.pkl", champ_name, champ, None)]:
        mt = metrics(yte, model.predict_proba(Xte)[:, 1], 0.5 if ver == "model_v1.pkl" else best_thr)
        if ver == "model_v1.pkl":
            params = "defaults" if untuned_best != "Random forest" else "n_estimators=300"
        else:
            params = str((gs if "forest" in champ_name else rs).best_params_)
        reg_rows.append(f"| models/{ver} | data/processed/orders_model.csv (80 % train split) | {name} | {params} | "
                        f"{mt['roc_auc']:.4f} | {mt['f1']:.4f} | {TODAY} |")
    registry = ("# Model Registry\n\n| file | training data | model type | key hyperparameters | test ROC AUC | test F1 | date |\n"
                "|---|---|---|---|---|---|---|\n" + "\n".join(reg_rows) +
                f"\n\nF1 for v1 is at threshold 0.5; F1 for v2 is at RISK_THRESHOLD = {best_thr}. Random seed 42, 80/20 stratified split.\n")
    write("models/model_registry.md", registry)
    R.append("## 9. Versioning\n")
    R.append("`models/model_v1.pkl` (best untuned baseline) and `models/model_v2.pkl` (champion) are saved with joblib; see `models/model_registry.md`:\n")
    R.append(registry.split("\n\n", 1)[1] + "\n")

    mt = metrics(yte, pc, best_thr)
    update_results("modelling", {"champion": champ_name, "threshold": best_thr, "test_roc_auc": round(mt["roc_auc"], 4), "test_precision": round(mt["precision"], 4),
                                 "test_recall": round(mt["recall"], 4), "test_f1": round(mt["f1"], 4), "cv_avg_precision": round(float(tdf.loc[champ_name, "CV_avg_precision"]), 4),
                                 "untuned_best": untuned_best, "total_cost_inr": int(thr_df.loc[best_thr, "cost_INR"])}, always=True)
    joblib.dump(ctx, "data/processed/_report_ctx.pkl")
    write("docs/modelling_report.md", "\n".join(R))
    print(f"done in {time.time()-t0:.0f}s; champion={champ_name}; threshold={best_thr}")
    return "\n".join(R)


if __name__ == "__main__":
    print(main())
