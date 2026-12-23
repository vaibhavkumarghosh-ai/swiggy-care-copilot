"""Run Part A end to end: audit, clean, EDA, features. Writes docs/data_audit.md, docs/eda_findings.md.

Run from repo root:  python -m src.run_part_a
"""
import platform

import numpy as np
import pandas as pd

from src.data import audit_orders, clean_orders, iqr_fences, read_orders
from src.features import (DISTANCE_EDGES, DISTANCE_LABELS, build_features)
from src.reporting import md, write

raw = read_orders("data/raw/orders.csv")
a = audit_orders(raw)

# ------------------------------------------------------------------ data_audit.md
dt = pd.DataFrame({"dtype": a["dtypes"], "missing": a["missing"]})
clean = clean_orders(raw, "data/processed/orders_clean.csv")
feats = build_features(clean)
feats.to_csv("data/processed/orders_features.csv", index=False)

rt, ag = raw["restaurant_rating"], raw["customer_age"]
lo, hi = iqr_fences(clean["order_value_inr"])
n_hv = int(clean.is_high_value_order.sum())
inj = int((clean.order_value_inr >= 4500).sum())
cod_big = int(((clean.payment_mode == "Cash on Delivery") & (clean.order_value_inr > 2000)).sum())
med_rt, med_age = clean_fill = (float(raw.drop_duplicates().restaurant_rating.median()),
                                float(raw.drop_duplicates().customer_age.median()))
dedup = raw.drop_duplicates()
hv_gold = clean[clean.is_high_value_order].membership_level.value_counts().to_dict()
hv_refund = clean[clean.is_high_value_order].refund_requested.mean() * 100
nhv_refund = clean[~clean.is_high_value_order].refund_requested.mean() * 100

audit = f"""# Data Audit (Part A)

Environment: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}.

## 1. Raw orders file (`data/raw/orders.csv`)

- Raw shape: **{a['shape'][0]} rows x {a['shape'][1]} columns**
- Fully duplicated rows: **{a['n_duplicates']}** (so {a['shape'][0]-a['n_duplicates']} unique orders)
- Unique customers: {raw.customer_id.nunique()}
- Refund rate after de-duplication: {clean.refund_requested.sum()} of {len(clean)} = {clean.refund_requested.mean()*100:.3f} %

### Data type and missing values per column (raw file)

{md(dt, floatfmt=".0f")}

Only `restaurant_rating` ({a['missing']['restaurant_rating']}) and `customer_age` ({a['missing']['customer_age']}) have missing cells in the raw file
({int(dedup.restaurant_rating.isna().sum())} and {int(dedup.customer_age.isna().sum())} after duplicates are removed).
`order_date` is stored as text (DD-MM-YYYY) and must be converted.

### `describe()` of numeric columns (raw)

{md(a['describe'].T)}

## 2. Cleaning choices (`clean_orders` in `src/data.py`)

1. **Duplicates.** `drop_duplicates(keep="first")` removes the {a['n_duplicates']} exact copies -> {len(clean)} rows, unique `order_id`.
   Duplicates would double-count some orders and, after a train/test split, let the same row appear in both sets (leakage).
2. **Dates.** `order_date` is converted with the explicit format `%d-%m-%Y`. Without a format, a date like 03-04-2026 can be read as 4 March instead of 3 April.
3. **Missing `restaurant_rating` -> median ({med_rt:.1f}).** Ratings are bounded (2.5 to 5.0), clipped at both ends and slightly skewed
   (skew {dedup.restaurant_rating.skew():.2f}). The median is not pulled by the pile-up at the limits, and it keeps every filled value a realistic rating.
4. **Missing `customer_age` -> median ({med_age:.0f}).** Age is roughly uniform from 18 to 65 (skew {dedup.customer_age.skew():.2f}), so median and mean are almost the same;
   the median is chosen because it is robust and always a plausible age. Both medians are saved to `data/processed/clean_params.json`
   so that a single order sent to the API is filled with exactly the same values.
5. **Outliers: flagged, not deleted.** `is_high_value_order` marks order values outside the 1.5 x IQR fences
   (lower {lo:.1f}, upper {hi:.1f} INR): **{n_hv} orders ({n_hv/len(clean)*100:.1f} %)** are flagged, of which {inj} are the injected 4,500 to 9,000 INR values.
   Deleting would be wrong here: order value is right-skewed by design (Silver customers average about 750 INR vs about 300 INR for others),
   so most flagged rows are genuine big orders ({hv_gold}), not errors. Deleting them would remove 10 % of the data and the highest-spending customers.
   Their refund rate is {hv_refund:.1f} % vs {nhv_refund:.1f} % for the rest, so they carry information. Tree models are not hurt by extreme values.
6. **Policy conflict noticed.** {cod_big} Cash on Delivery order(s) exceed the 2,000 INR cap of policy P06. This is synthetic noise; it is kept, and mentioned in the README limitations.

Result: **{len(clean)} rows, {int(clean.isna().sum().sum())} missing cells, unique order_id = {clean.order_id.is_unique}**. Saved to `data/processed/orders_clean.csv`.

## 3. Feature engineering (`build_features` in `src/features.py`)

- **Date-time:** `order_month`, `order_dayofweek` (Mon = 0), `is_weekend`.
- **Derived:** `delay_min = actual - promised`, `delay_ratio = delay_min / promised_eta_min`, `value_per_item = order_value / items_count`.
- **Binned:** `distance_band` with manual edges **{DISTANCE_EDGES[:-1]} and infinity** and labels {DISTANCE_LABELS}.
  Distances run from {clean.delivery_distance_km.min()} to {clean.delivery_distance_km.max()} km, so every row lands in a band (missing bands: {int(feats.distance_band.isna().sum())}).
  Counts: {feats.distance_band.value_counts().to_dict()}.
- **Ordinal:** `membership_level_code` with the explicit map Basic = 0, Silver = 1, Gold = 2.
  An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which wrongly puts Gold below Silver and breaks the real order of membership level.
  Any model or distance that uses the number as a magnitude would then learn the wrong relationship.
- **One-hot:** `city_tier`, `cuisine_category`, `payment_mode`, `weather` (fixed category lists, so one order from the API gets the same columns as the full table).
- Kept for joins and target: `order_id`, `customer_id`, `refund_requested`.
- Output: **{feats.shape[0]} rows x {feats.shape[1]} columns**, saved to `data/processed/orders_features.csv`.

### Why no scaling in `build_features`

Scaling needs a mean and standard deviation. If they were computed here on all rows, information from the test rows would leak into the training features.
Scaling is therefore done inside modelling (Part B), with the scaler fitted on the training part only and then applied to the test part.
**Known simplification:** the cleaning statistics (the two medians, the IQR fences) and the customer segmentation in Part B are computed on all rows,
including rows that later fall in the test set. This is a small leak of distribution information, accepted to keep the pipeline simple.
"""
write("docs/data_audit.md", audit)

# ------------------------------------------------------------------ eda_findings.md
cols4 = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
five = pd.DataFrame({c: clean[c].quantile([0, .25, .5, .75, 1]).values for c in cols4},
                    index=["min", "Q1", "median", "Q3", "max"]).T
skew = clean[cols4].skew()
most = skew.abs().idxmax()
out_rows = []
for c in cols4:
    l, h = iqr_fences(clean[c])
    nl, nh = int((clean[c] < l).sum()), int((clean[c] > h).sum())
    out_rows.append([c, l, h, nl, nh, nl + nh])
outl = pd.DataFrame(out_rows, columns=["column", "lower_fence", "upper_fence", "below", "above", "total"]).set_index("column")

num = feats.drop(columns=["order_id", "customer_id", "order_date", "distance_band"])
num = num[[c for c in num.columns if num[c].nunique() > 2 or c in ("is_weekend", "refund_requested")]]  # skip one-hot dummies
corr = num.corr()["refund_requested"].drop("refund_requested")
corr = corr.reindex(corr.abs().sort_values(ascending=False).index).to_frame("correlation")
corr["abs_correlation"] = corr.correlation.abs()

def rate(col):
    g = clean.groupby(col)["refund_requested"].agg(orders="count", refunds="sum", refund_rate_pct=lambda s: s.mean() * 100)
    return g

reason = {
    "order_value_inr": "a few very large orders (up to 9,000 INR) stretch the right tail far above the median",
    "delivery_distance_km": "distances follow a gamma shape with a long right tail",
    "actual_delivery_min": "rare very late deliveries (the 7 % extra delay of about 35 minutes) create a long right tail",
    "restaurant_rating": "ratings are capped at 5.0, which squeezes the right side and leaves a longer left tail",
}
eda = f"""# EDA Findings (Part A)

All numbers are computed on the cleaned table (`data/processed/orders_clean.csv`, {len(clean)} orders).

## (a) Five-number summaries

{md(five, floatfmt=".2f")}

Skewness (pandas, sample): {', '.join(f'{c} = {skew[c]:.2f}' for c in cols4)}.

**Most skewed: `{most}` (skew {skew[most]:.2f})** because {reason[most]}.

## (b) Outliers by the 1.5 x IQR rule

{md(outl.astype({"below": int, "above": int, "total": int}), floatfmt=".2f")}

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

Pearson correlation; one-hot dummy columns are left out. Derived columns from `build_features` are included.

{md(corr, floatfmt=".4f")}

The strongest links are the delivery delay columns (`delay_min`, `delay_ratio`, `actual_delivery_min`). All correlations are small in size because only about 10.7 % of orders are refunds.

## (d) Refund rate by group (group-by aggregation)

### By city_tier
{md(rate('city_tier'), floatfmt='.2f')}

### By payment_mode
{md(rate('payment_mode'), floatfmt=".2f")}

### By weather
{md(rate('weather'), floatfmt=".2f")}

Tier-2 cities ({rate('city_tier').loc['Tier-2','refund_rate_pct']:.1f} % vs {rate('city_tier').loc['Metro','refund_rate_pct']:.1f} % for Metro) and rainy days ({rate('weather').loc['Rain','refund_rate_pct']:.1f} % vs {rate('weather').loc['Clear','refund_rate_pct']:.1f} %) have higher refund rates, in line with the extra delays they bring.
Among payment modes, {rate('payment_mode').refund_rate_pct.idxmax()} is highest ({rate('payment_mode').refund_rate_pct.max():.1f} %) and {rate('payment_mode').refund_rate_pct.idxmin()} is lowest ({rate('payment_mode').refund_rate_pct.min():.1f} %); the differences between payment modes are small compared with the delay effect.
"""
write("docs/eda_findings.md", eda)
print("Part A done:", clean.shape, feats.shape)
print(five.round(2)); print(outl.round(1)); print(corr.head(8)); print(rate("city_tier")); print(rate("payment_mode")); print(rate("weather"))
print("most skewed", most, skew.round(2).to_dict())
