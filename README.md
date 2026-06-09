# Ecuador Retail Sales Forecasting

A multi-store, multi-family sales forecasting system built on Corporación Favorita retail data (3M rows, 54 stores, 33 product families, 4.5 years). Benchmarks four models from naive baseline to gradient boosting, then applies three targeted improvements achieving a **13.3% RMSLE reduction**.
![Dashboard Preview](assets/dashboard_preview.png)

---

## Results

### Baseline benchmark

| Model | RMSLE | MAPE |
|---|---|---|
| Naive (lag_7) | 0.7273 | 51.50% |
| Ridge Regression | 0.5437 | 38.77% |
| Random Forest | 0.4977 | 35.57% |
| HistGradientBoosting | 0.4833 | 34.58% |
| **Ensemble (HGB+RF)** | **0.4821** | **34.46%** |

### Improved pipeline

| Stage | RMSLE | vs Baseline |
|---|---|---|
| Baseline (global HGB) | 0.4833 | — |
| + Per-family HGB | 0.4199 | -13.1% |
| + Two-stage for zero families | **0.4189** | **-13.3%** |

---

## Three improvements

### 1. Cross-store lag feature
For each store-family-date, computes the mean log(sales+1) of the same family across all 54 stores 7 days ago. Captures national demand shocks — product launches, national promotions, macroeconomic events — that affect all stores simultaneously.

### 2. Per-family HGB models (biggest gain: -13.1%)
Trains a separate HistGradientBoosting model per product family instead of one global model. Each family has fundamentally different demand dynamics:

| Family | RMSLE | Zero % | Notes |
|---|---|---|---|
| DAIRY | 0.173 | 1% | Most predictable |
| BREAD/BAKERY | 0.189 | 1% | |
| PRODUCE | 0.194 | 1% | |
| GROCERY I | 0.196 | 1% | Highest volume |
| DELI | 0.198 | 1% | |
| HOME CARE | 0.213 | 1% | |
| BEVERAGES | 0.230 | 1% | |
| MEATS | 0.233 | 1% | |
| PERSONAL CARE | 0.230 | 1% | |
| CLEANING | 0.251 | 1% | |
| BOOKS | 0.275 | 89% | Improved by 2-stage |
| BABY CARE | 0.284 | 86% | Improved by 2-stage |
| GROCERY II | 0.544 | 5% | |
| LINGERIE | 0.616 | 10% | |
| LIQUOR,WINE,BEER | 0.900 | 3% | Hardest — high December spike |

A global model compromises across all 33 families simultaneously. Per-family models let each family's seasonality, zero-inflation rate, and promotional sensitivity have its own learned parameters.

### 3. Two-stage model for intermittent demand
Nine families with 40%+ zero-sales days get a two-stage treatment:

- **Stage 1:** HistGradientBoostingClassifier → P(sales > 0 | features)
- **Stage 2:** HistGradientBoostingRegressor trained on non-zero rows only → E[log(sales+1) | sales > 0]
- **Final:** Stage2 × P(nonzero)

BOOKS improved 0.342 → 0.275 with this approach. Zero and non-zero sales have different structural drivers — the classifier learns when items will sell at all, separately from the amount model.

---

## Key EDA findings

- December is 2x average monthly sales — the single largest seasonal spike
- Saturday has the highest daily sales; Monday the lowest
- WTI oil crash (Nov 2014) visibly depressed consumer spending — r=0.38 with total daily sales
- Transaction count (txn_lag7) has r=0.87 correlation with store daily sales — strongest single predictor
- 31% of all rows have zero sales; 9 families have 40%+ zero days

---

## Feature engineering — 39 features across 9 groups

| Group | Features |
|---|---|
| Calendar | dow, month, year, day_of_month, week_of_year, quarter, is_weekend |
| Cyclical | dow_sin, dow_cos, month_sin, month_cos |
| Payday | is_payday, days_to_payday (Ecuador gov pays 15th & last of month) |
| Holiday | is_national_holiday, is_regional_holiday, is_local_holiday, is_any_holiday, is_event, is_bridge |
| Oil | oil_price, oil_lag7 |
| Promotion | promo_lag1, promo_lag7 |
| Lag | lag_1, lag_7, lag_14, lag_28, lag_35, lag_364 |
| Rolling | roll_mean_7, roll_std_7, roll_mean_14, roll_mean_28 |
| Cross-store | cross_store_lag7 — mean family sales across all stores, lag 7 |

**Holiday locale-awareness:** National holidays affect all 54 stores. Regional holidays match by store state. Local holidays match by store city. A local holiday in Quito does not affect a store in Guayaquil.

**Payday cycles:** Ecuador government pays on the 15th and last day of each month. `is_payday` and `days_to_payday` model the resulting consumption spike explicitly.

---

## Project structure

```
ecuador-sales-forecasting/
├── src/
│   ├── features.py          # Feature engineering pipeline (39 features)
│   ├── train_models.py      # Baseline model benchmark (5 models)
│   ├── improved_models.py   # Per-family + 2-stage + cross-store improvements
│   └── app.py               # Streamlit dashboard
├── results/
│   ├── val_predictions.csv
│   ├── val_predictions_improved.csv
│   ├── model_results.json
│   ├── improved_results.json
│   ├── feature_importance.csv
│   └── figures/             # 16 EDA + benchmark plots
├── data/                    # Download from Kaggle (not committed)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/harshp9945/ecuador-sales-forecasting.git
cd ecuador-sales-forecasting
pip install -r requirements.txt

# Download from: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
# Place all CSVs in data/

python src/train_models.py      # baseline benchmark
python src/improved_models.py   # per-family + 2-stage improvements
streamlit run src/app.py        # dashboard
```

---

## Dataset

**Store Sales — Time Series Forecasting** (Kaggle)
Corporación Favorita, Ecuador · 3,000,888 rows · 54 stores · 33 product families · 2013–2017

---

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · matplotlib · seaborn

---

## License

MIT
