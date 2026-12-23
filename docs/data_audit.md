# Data Audit (Part A)

Environment: Python 3.12.3, NumPy 2.5.4, pandas 3.0.6.

## 1. Raw orders file (`data/raw/orders.csv`)

- Raw shape: **4080 rows x 21 columns**
- Fully duplicated rows: **80** (so 4000 unique orders)
- Unique customers: 1048
- Refund rate after de-duplication: 427 of 4000 = 10.675 %

### Data type and missing values per column (raw file)

|                      | dtype   |   missing |
|:---------------------|:--------|----------:|
| order_id             | str     |         0 |
| customer_id          | str     |         0 |
| order_date           | str     |         0 |
| order_hour           | int64   |         0 |
| city                 | str     |         0 |
| city_tier            | str     |         0 |
| cuisine_category     | str     |         0 |
| membership_level     | str     |         0 |
| payment_mode         | str     |         0 |
| weather              | str     |         0 |
| items_count          | int64   |         0 |
| order_value_inr      | int64   |         0 |
| delivery_distance_km | float64 |         0 |
| promised_eta_min     | int64   |         0 |
| actual_delivery_min  | int64   |         0 |
| restaurant_rating    | float64 |       169 |
| customer_age         | float64 |       195 |
| customer_tenure_days | int64   |         0 |
| orders_last_90d      | int64   |         0 |
| avg_order_value_inr  | int64   |         0 |
| refund_requested     | int64   |         0 |

Only `restaurant_rating` (169) and `customer_age` (195) have missing cells in the raw file
(165 and 189 after duplicates are removed).
`order_date` is stored as text (DD-MM-YYYY) and must be converted.

### `describe()` of numeric columns (raw)

|                      |     count |     mean |      std |      min |      25% |      50% |      75% |       max |
|:---------------------|----------:|---------:|---------:|---------:|---------:|---------:|---------:|----------:|
| order_hour           | 4080.0000 |  17.2833 |   3.7804 |  10.0000 |  14.0000 |  18.0000 |  20.0000 |   23.0000 |
| items_count          | 4080.0000 |   3.5892 |   1.5836 |   1.0000 |   2.0000 |   3.0000 |   5.0000 |    9.0000 |
| order_value_inr      | 4080.0000 | 397.3439 | 370.3997 |  95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |
| delivery_distance_km | 4080.0000 |   4.1320 |   2.3687 |   0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |
| promised_eta_min     | 4080.0000 |  36.5123 |   9.9172 |  15.0000 |  29.0000 |  35.0000 |  42.0000 |   80.0000 |
| actual_delivery_min  | 4080.0000 |  50.9583 |  18.8397 |  13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |
| restaurant_rating    | 3911.0000 |   4.0840 |   0.4919 |   2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 |
| customer_age         | 3885.0000 |  40.7977 |  13.8887 |  18.0000 |  28.0000 |  41.0000 |  53.0000 |   65.0000 |
| customer_tenure_days | 4080.0000 | 557.5735 | 293.4215 |   3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.0000 |
| orders_last_90d      | 4080.0000 |  10.9130 |   5.7751 |   1.0000 |   5.0000 |  13.0000 |  15.0000 |   22.0000 |
| avg_order_value_inr  | 4080.0000 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 |  963.0000 |
| refund_requested     | 4080.0000 |   0.1069 |   0.3090 |   0.0000 |   0.0000 |   0.0000 |   0.0000 |    1.0000 |

## 2. Cleaning choices (`clean_orders` in `src/data.py`)

1. **Duplicates.** `drop_duplicates(keep="first")` removes the 80 exact copies -> 4000 rows, unique `order_id`.
   Duplicates would double-count some orders and, after a train/test split, let the same row appear in both sets (leakage).
2. **Dates.** `order_date` is converted with the explicit format `%d-%m-%Y`. Without a format, a date like 03-04-2026 can be read as 4 March instead of 3 April.
3. **Missing `restaurant_rating` -> median (4.1).** Ratings are bounded (2.5 to 5.0), clipped at both ends and slightly skewed
   (skew -0.14). The median is not pulled by the pile-up at the limits, and it keeps every filled value a realistic rating.
4. **Missing `customer_age` -> median (41).** Age is roughly uniform from 18 to 65 (skew -0.01), so median and mean are almost the same;
   the median is chosen because it is robust and always a plausible age. Both medians are saved to `data/processed/clean_params.json`
   so that a single order sent to the API is filled with exactly the same values.
5. **Outliers: flagged, not deleted.** `is_high_value_order` marks order values outside the 1.5 x IQR fences
   (lower -31.0, upper 705.0 INR): **410 orders (10.2 %)** are flagged, of which 8 are the injected 4,500 to 9,000 INR values.
   Deleting would be wrong here: order value is right-skewed by design (Silver customers average about 750 INR vs about 300 INR for others),
   so most flagged rows are genuine big orders ({'Silver': 355, 'Basic': 48, 'Gold': 7}), not errors. Deleting them would remove 10 % of the data and the highest-spending customers.
   Their refund rate is 12.7 % vs 10.4 % for the rest, so they carry information. Tree models are not hurt by extreme values.
6. **Policy conflict noticed.** 1 Cash on Delivery order(s) exceed the 2,000 INR cap of policy P06. This is synthetic noise; it is kept, and mentioned in the README limitations.

Result: **4000 rows, 0 missing cells, unique order_id = True**. Saved to `data/processed/orders_clean.csv`.

## 3. Feature engineering (`build_features` in `src/features.py`)

- **Date-time:** `order_month`, `order_dayofweek` (Mon = 0), `is_weekend`.
- **Derived:** `delay_min = actual - promised`, `delay_ratio = delay_min / promised_eta_min`, `value_per_item = order_value / items_count`.
- **Binned:** `distance_band` with manual edges **[0, 2, 4, 6, 8] and infinity** and labels ['0-2km', '2-4km', '4-6km', '6-8km', '8km+'].
  Distances run from 0.4 to 14.0 km, so every row lands in a band (missing bands: 0).
  Counts: {'2-4km': 1471, '4-6km': 1021, '0-2km': 758, '6-8km': 471, '8km+': 279}.
- **Ordinal:** `membership_level_code` with the explicit map Basic = 0, Silver = 1, Gold = 2.
  An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which wrongly puts Gold below Silver and breaks the real order of membership level.
  Any model or distance that uses the number as a magnitude would then learn the wrong relationship.
- **One-hot:** `city_tier`, `cuisine_category`, `payment_mode`, `weather` (fixed category lists, so one order from the API gets the same columns as the full table).
- Kept for joins and target: `order_id`, `customer_id`, `refund_requested`.
- Output: **4000 rows x 37 columns**, saved to `data/processed/orders_features.csv`.

### Why no scaling in `build_features`

Scaling needs a mean and standard deviation. If they were computed here on all rows, information from the test rows would leak into the training features.
Scaling is therefore done inside modelling (Part B), with the scaler fitted on the training part only and then applied to the test part.
**Known simplification:** the cleaning statistics (the two medians, the IQR fences) and the customer segmentation in Part B are computed on all rows,
including rows that later fall in the test set. This is a small leak of distribution information, accepted to keep the pipeline simple.
