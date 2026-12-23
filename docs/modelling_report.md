# Modelling Report (Part B)

## 1. Customer segments (K-Means)

One row per customer (1048 customers); columns `orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days`, standardised with `StandardScaler`; K-Means with `random_state=42`, `n_init=10`.

|   K |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 | 1473.6338 |       0.5337 |
|   3 |  465.9061 |       0.7000 |
|   4 |  362.4480 |       0.5825 |
|   5 |  305.2331 |       0.5777 |
|   6 |  260.3505 |       0.4919 |

**Chosen K = 3.** Silhouette is highest at K = 3 (0.7000) and falls for every larger K, while inertia drops sharply from K = 2 to K = 3 (1474 -> 466) and only gradually afterwards (the elbow). Both measures agree on K = 3, which also gives three easy-to-describe customer groups.

### Segment profile

|   segment | name                |   n_customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   refund_rate_pct |   n_orders |
|----------:|:--------------------|--------------:|------------------:|----------------------:|-----------------------:|------------------:|-----------:|
|         0 | New / occasional    |           366 |              2.22 |                325.95 |                  60.99 |             11.41 |        675 |
|         1 | Frequent loyalists  |           412 |             14.00 |                278.58 |                 704.57 |              9.90 |       2605 |
|         2 | Big-basket regulars |           270 |              5.12 |                740.00 |                 510.99 |             12.78 |        720 |

Segment names are based on the profile: highest order frequency = frequent loyalists, shortest tenure = new / occasional, remaining group with the largest basket = big-basket regulars. Files written: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`.

## 2. Train / test split

`train_test_split(test_size=0.2, random_state=42, stratify=refund_requested)`; `segment` one-hot encoded (`segment_0` ... `segment_2`); 35 model features.

|             |   rows |   refund=1 |   refund=0 |   refund_rate_pct |
|:------------|-------:|-----------:|-----------:|------------------:|
| train (80%) |   3200 |        342 |       2858 |            10.688 |
| test (20%)  |    800 |         85 |        715 |            10.625 |

## 3. Baseline and the right metric

Always predicting "no refund" gives test accuracy **0.8938** (89.38 %). Accuracy is a poor measure here because about 89 % of orders are non-refunds, so a model that never flags a single refund scores very high while being useless. Care managers need to find the refunds, so recall, precision, F1 and ROC AUC are used.

### Logistic regression (scaler fitted on the training part only, threshold 0.5): test confusion matrix

|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           713 |             2 |
| actual 1 (refund)    |            67 |            18 |

| model               |   precision |   recall |     f1 |   roc_auc |
|:--------------------|------------:|---------:|-------:|----------:|
| Logistic regression |      0.9000 |   0.2118 | 0.3429 |    0.7908 |

## 4. Ensembles and 5-fold cross-validation

Test-set metrics at threshold 0.5 (untuned models):

| model               |   precision |   recall |     f1 |   roc_auc |
|:--------------------|------------:|---------:|-------:|----------:|
| Logistic regression |      0.9000 |   0.2118 | 0.3429 |    0.7908 |
| Random forest       |      0.9412 |   0.1882 | 0.3137 |    0.7442 |
| XGBoost             |      0.6296 |   0.2000 | 0.3036 |    0.6929 |

5-fold stratified cross-validation of ROC AUC on the **training part only** (scaler is refitted inside each fold for the logistic regression):

| model               |   train_AUC |   CV_AUC_mean |   CV_AUC_std |   gap_train_minus_CV |   test_AUC |
|:--------------------|------------:|--------------:|-------------:|---------------------:|-----------:|
| Logistic regression |      0.7867 |        0.7640 |       0.0242 |               0.0226 |     0.7908 |
| Random forest       |      1.0000 |        0.7336 |       0.0174 |               0.2664 |     0.7442 |
| XGBoost             |      1.0000 |        0.7167 |       0.0309 |               0.2833 |     0.6929 |

- **Logistic regression:** train AUC 0.7867 vs CV AUC 0.7640, gap 0.0226 -> no meaningful overfitting.
- **Random forest:** train AUC 1.0000 vs CV AUC 0.7336, gap 0.2664 -> strong overfitting.
- **XGBoost:** train AUC 1.0000 vs CV AUC 0.7167, gap 0.2833 -> strong overfitting.

Random forest out-of-bag score (untuned, accuracy-based): 0.9059.

The best untuned model by cross-validated AUC is **Logistic regression** (CV AUC 0.7640); it is saved as `models/model_v1.pkl`.

## 5. Hyperparameter tuning

Scoring metric for both searches: **average precision (area under the precision-recall curve)**. With only about 11 % positives, PR-AUC measures how well the model ranks the rare refund orders and is not inflated by the many easy negatives; unlike accuracy it needs no threshold. ROC AUC is still reported on the test set.

- Grid search (random forest): grid of 3 x 3 x 3 = **27 combinations** x 5 folds = 135 fits. Grid: `{'max_depth': [4, 6, 8], 'min_samples_leaf': [5, 10, 20], 'max_features': ['sqrt', 0.3, 0.5]}`.
- Randomized search (XGBoost): **20 sampled combinations** (`n_iter=20`) x 5 folds = 100 fits, drawn from a space of 3888 possible combinations.
- Best random forest parameters: `{'max_depth': 6, 'max_features': 0.5, 'min_samples_leaf': 20}`
- Best XGBoost parameters: `{'subsample': 0.7, 'reg_lambda': 1, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}`

Cross-validated score (training part) and test-set metrics (threshold 0.5) of `best_estimator_`:

| model               |   CV_avg_precision |   precision |   recall |     f1 |   roc_auc |
|:--------------------|-------------------:|------------:|---------:|-------:|----------:|
| Tuned random forest |             0.4077 |      1.0000 |   0.2000 | 0.3333 |    0.7859 |
| Tuned XGBoost       |             0.4093 |      0.8571 |   0.2118 | 0.3396 |    0.7869 |

**Champion: Tuned XGBoost**, chosen by the higher cross-validated average precision (0.4093), not by test score. Saved as `models/model_v2.pkl`.

Notes: the two tuned models are almost tied (CV average precision differs by only 0.0017, well inside the fold-to-fold noise), so the champion label is a narrow call. The best random forest sits on the edge of the grid for max_features = 0.5, min_samples_leaf = 20, so a wider grid might do slightly better. The tuned models reach about the same test ROC AUC as the plain logistic regression, because the refund signal in this data is mostly one simple relationship (late delivery and low rating).

## 6. Decision threshold with cost

Cost model: each false positive costs INR 15, each false negative costs INR 120. Computed on the test set (an exception to the rule that nothing is decided on test data; the chosen threshold is therefore slightly optimistic).

|   threshold |   TP |   FP |   FN |   TN |   precision |   recall |     f1 |   cost_INR |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-----------:|
|      0.2000 |   38 |   73 |   47 |  642 |      0.3423 |   0.4471 | 0.3878 |       6735 |
|      0.3000 |   29 |   24 |   56 |  691 |      0.5472 |   0.3412 | 0.4203 |       7080 |
|      0.4000 |   26 |    7 |   59 |  708 |      0.7879 |   0.3059 | 0.4407 |       7185 |
|      0.5000 |   18 |    3 |   67 |  712 |      0.8571 |   0.2118 | 0.3396 |       8085 |

**Cheapest threshold: 0.2** (total cost INR 6735); recorded as `RISK_THRESHOLD` in `src/predict.py`.

Note: the cheapest threshold is the lowest one in the required grid, so the cost is still falling at the edge; an even lower threshold might be cheaper. The brief fixes the grid at 0.2 to 0.5, so 0.2 is used. A low threshold fits this cost model because missing a refund (INR 120) costs eight times more than a false alarm (INR 15).

## 7. Regularization and interpretation

Same scaled training data, same strength `C = 0.05`. L2: `l1_ratio=0`, solver `lbfgs`. L1: `l1_ratio=1`, solver `liblinear` (lbfgs does not support L1). (In scikit-learn 1.8+ the `penalty` argument is deprecated and replaced by `l1_ratio`.)

|            |   zero coefficients |   non-zero |   test ROC AUC |
|:-----------|--------------------:|-----------:|---------------:|
| L2 (ridge) |                   0 |         35 |         0.7932 |
| L1 (lasso) |                  29 |          6 |         0.7965 |

Features removed (coefficient exactly 0) by L1: `order_hour`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `avg_order_value_inr`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `cuisine_category_Biryani`, `cuisine_category_Fast Food`, `cuisine_category_Desserts`, `cuisine_category_Chinese`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_0`, `segment_1`, `segment_2`.

Features kept by L1 (scaled coefficient): `delay_min` (+0.898), `restaurant_rating` (-0.347), `payment_mode_UPI` (-0.083), `items_count` (+0.077), `actual_delivery_min` (+0.041), `orders_last_90d` (-0.040). L1 drops `weather` and `city_tier` because their effect already travels through the delay columns it keeps.

Random forest (tuned) out-of-bag score: **0.9041** (untuned forest: 0.9059).

Top ten features by impurity importance, with permutation importance on the test set (`scoring="roc_auc"`, 10 repeats; reporting only, nothing chosen from it). A feature is counted as carrying real signal when its mean AUC drop is more than 2 standard deviations above zero.

|                      |   impurity_importance |   permutation_AUC_drop_mean |    std | carries_signal   |
|:---------------------|----------------------:|----------------------------:|-------:|:-----------------|
| delay_min            |                0.3181 |                      0.0419 | 0.0143 | yes              |
| delay_ratio          |                0.2144 |                      0.0549 | 0.0185 | yes              |
| actual_delivery_min  |                0.1634 |                      0.0150 | 0.0056 | yes              |
| restaurant_rating    |                0.0839 |                      0.0256 | 0.0107 | yes              |
| value_per_item       |                0.0242 |                      0.0001 | 0.0026 | no               |
| avg_order_value_inr  |                0.0236 |                      0.0013 | 0.0033 | no               |
| delivery_distance_km |                0.0216 |                     -0.0014 | 0.0019 | no               |
| order_value_inr      |                0.0204 |                      0.0002 | 0.0019 | no               |
| promised_eta_min     |                0.0191 |                     -0.0008 | 0.0014 | no               |
| customer_tenure_days |                0.0156 |                     -0.0016 | 0.0005 | no               |

**Business sense:** the four top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) are exactly what drives a refund request in real life: orders that arrive much later than promised and food from poorly rated restaurants. The other six rank high on impurity only because continuous columns with many distinct values give a forest many chances to split by luck; permutation importance shows they add nothing on unseen data.

Features among the ten with no real signal by permutation: `value_per_item`, `avg_order_value_inr`, `delivery_distance_km`, `order_value_inr`, `promised_eta_min`, `customer_tenure_days`.

## 8. Fairness check (Metro vs Tier-2)

Champion at RISK_THRESHOLD = 0.2.

|        |   test orders |   actual refunds |   share predicted risky |   recall |   precision |
|:-------|--------------:|-----------------:|------------------------:|---------:|------------:|
| Metro  |           634 |               67 |                  0.1246 |   0.4328 |      0.3671 |
| Tier-2 |           166 |               18 |                  0.1928 |   0.5000 |      0.2812 |

Absolute gaps (Metro vs Tier-2): share predicted risky = 0.0682; recall = 0.0672; precision = 0.0858.

Rule used: a gap of up to 10 percentage points counts as acceptable for a system that only sends orders to human review. Demographic parity gap 0.068: acceptable. Precision gap 0.086: acceptable. Recall gap 0.067: acceptable. Tier-2 has only 18 positive test orders, so its recall has a standard error of about 0.12, which is as large as the gap itself; the gaps are indicative only and cannot show real bias. Tier-2 orders are flagged more often (their deliveries really are later), with lower precision, so the cost to Tier-2 customers is a few extra proactive checks, not a denied refund. **Mitigation to try if the gap were unacceptable:** choose a separate threshold per city tier on a validation set (or re-weight Tier-2 rows during training) so recall is equalised, and collect more Tier-2 data before trusting the numbers.

### Other groups (membership, payment mode, age band, weather)

| group                     |   test orders |   actual refunds |   share predicted risky |   recall |   precision |
|:--------------------------|--------------:|-----------------:|------------------------:|---------:|------------:|
| membership: Basic         |           133 |               15 |                  0.1353 |   0.3333 |      0.2778 |
| membership: Silver        |           221 |               27 |                  0.1991 |   0.5185 |      0.3182 |
| membership: Gold          |           446 |               43 |                  0.1099 |   0.4419 |      0.3878 |
| payment: UPI              |           423 |               49 |                  0.1277 |   0.3673 |      0.3333 |
| payment: Card             |           137 |               11 |                  0.1387 |   0.3636 |      0.2105 |
| payment: Cash on Delivery |           154 |               16 |                  0.1688 |   0.6875 |      0.4231 |
| payment: Wallet           |            86 |                9 |                  0.1395 |   0.5556 |      0.4167 |
| age: under 30             |           191 |               23 |                  0.1518 |   0.4783 |      0.3793 |
| age: 30 to 44             |           260 |               31 |                  0.1538 |   0.5484 |      0.4250 |
| age: 45 and over          |           349 |               31 |                  0.1203 |   0.3226 |      0.2381 |
| weather: Rain             |           160 |               24 |                  0.3063 |   0.5833 |      0.2857 |
| weather: Clear            |           640 |               61 |                  0.0969 |   0.3934 |      0.3871 |

Among groups with at least 15 actual refunds in the test set, recall ranges from 0.323 (age: 45 and over) to 0.688 (payment: Cash on Delivery), and the share flagged as risky from 0.097 to 0.306. Groups with fewer than about 20 refunds have recall standard errors above 0.1, so differences there are indicative only. No group is excluded from the model's scoring; the check is descriptive and does not by itself prove or rule out unfair treatment.

## 9. Versioning

`models/model_v1.pkl` (best untuned baseline) and `models/model_v2.pkl` (champion) are saved with joblib; see `models/model_registry.md`:

| file | training data | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|---|---|
| models/model_v1.pkl | data/processed/orders_model.csv (80 % train split) | Logistic regression | defaults | 0.7908 | 0.3429 | 2026-12-19 |
| models/model_v2.pkl | data/processed/orders_model.csv (80 % train split) | Tuned XGBoost | {'subsample': 0.7, 'reg_lambda': 1, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8} | 0.7869 | 0.3878 | 2026-12-19 |

F1 for v1 is at threshold 0.5; F1 for v2 is at RISK_THRESHOLD = 0.2. Random seed 42, 80/20 stratified split.

