# Model Registry

| file | training data | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|---|---|
| models/model_v1.pkl | data/processed/orders_model.csv (80 % train split) | Logistic regression | defaults | 0.7908 | 0.3429 | 2026-12-19 |
| models/model_v2.pkl | data/processed/orders_model.csv (80 % train split) | Tuned XGBoost | {'subsample': 0.7, 'reg_lambda': 1, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8} | 0.7869 | 0.3878 | 2026-12-19 |

F1 for v1 is at threshold 0.5; F1 for v2 is at RISK_THRESHOLD = 0.2. Random seed 42, 80/20 stratified split.
