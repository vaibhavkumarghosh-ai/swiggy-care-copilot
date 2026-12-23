# EDA Findings (Part A)

All numbers are computed on the cleaned table (`data/processed/orders_clean.csv`, 4000 orders).

## (a) Five-number summaries

|                      |   min |     Q1 |   median |     Q3 |     max |
|:---------------------|------:|-------:|---------:|-------:|--------:|
| order_value_inr      | 95.00 | 245.00 |   311.00 | 429.00 | 8874.00 |
| delivery_distance_km |  0.40 |   2.40 |     3.70 |   5.40 |   14.00 |
| actual_delivery_min  | 13.00 |  39.00 |    49.00 |  59.00 |  290.00 |
| restaurant_rating    |  2.50 |   3.80 |     4.10 |   4.40 |    5.00 |

Skewness (pandas, sample): order_value_inr = 12.59, delivery_distance_km = 1.06, actual_delivery_min = 2.60, restaurant_rating = -0.14.

**Most skewed: `order_value_inr` (skew 12.59)** because a few very large orders (up to 9,000 INR) stretch the right tail far above the median.

## (b) Outliers by the 1.5 x IQR rule

| column               |   lower_fence |   upper_fence |   below |   above |   total |
|:---------------------|--------------:|--------------:|--------:|--------:|--------:|
| order_value_inr      |        -31.00 |        705.00 |       0 |     410 |     410 |
| delivery_distance_km |         -2.10 |          9.90 |       0 |     105 |     105 |
| actual_delivery_min  |          9.00 |         89.00 |       0 |     105 |     105 |
| restaurant_rating    |          2.90 |          5.30 |      23 |       0 |      23 |

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

Pearson correlation; one-hot dummy columns are left out. Derived columns from `build_features` are included.

|                       |   correlation |   abs_correlation |
|:----------------------|--------------:|------------------:|
| delay_min             |        0.3859 |            0.3859 |
| delay_ratio           |        0.3592 |            0.3592 |
| actual_delivery_min   |        0.3323 |            0.3323 |
| restaurant_rating     |       -0.1200 |            0.1200 |
| order_hour            |        0.0784 |            0.0784 |
| items_count           |        0.0503 |            0.0503 |
| avg_order_value_inr   |        0.0366 |            0.0366 |
| orders_last_90d       |       -0.0364 |            0.0364 |
| membership_level_code |       -0.0302 |            0.0302 |
| customer_tenure_days  |       -0.0175 |            0.0175 |
| delivery_distance_km  |        0.0161 |            0.0161 |
| value_per_item        |       -0.0158 |            0.0158 |
| promised_eta_min      |        0.0143 |            0.0143 |
| customer_age          |       -0.0072 |            0.0072 |
| order_month           |       -0.0059 |            0.0059 |
| order_dayofweek       |        0.0033 |            0.0033 |
| order_value_inr       |        0.0032 |            0.0032 |
| is_weekend            |       -0.0006 |            0.0006 |

The strongest links are the delivery delay columns (`delay_min`, `delay_ratio`, `actual_delivery_min`). All correlations are small in size because only about 10.7 % of orders are refunds.

## (d) Refund rate by group (group-by aggregation)

### By city_tier
| city_tier   |   orders |   refunds |   refund_rate_pct |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.10 |

### By payment_mode
| payment_mode     |   orders |   refunds |   refund_rate_pct |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.10 |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

### By weather
| weather   |   orders |   refunds |   refund_rate_pct |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |

Tier-2 cities (13.1 % vs 10.1 % for Metro) and rainy days (14.7 % vs 9.7 %) have higher refund rates, in line with the extra delays they bring.
Among payment modes, Cash on Delivery is highest (12.1 %) and UPI is lowest (10.1 %); the differences between payment modes are small compared with the delay effect.
