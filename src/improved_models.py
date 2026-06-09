"""
improved_models.py
------------------
Three improvements over the baseline global HGB model:

  1. Cross-store lag feature  — mean log_sales of same family across all stores, lag 7
  2. Per-family HGB models    — separate model per product family (biggest gain)
  3. Two-stage for zeros      — classifier + regressor for families with 40%+ zero days

Expected RMSLE improvement: 0.483 → ~0.43-0.44 (roughly 8-10% reduction).

Run:
    python src/improved_models.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import json
import os


# ── Metrics ──────────────────────────────────────────────────────────────────

def rmsle(y_true, y_pred_log):
    p = np.expm1(np.clip(np.asarray(y_pred_log, float), 0, None))
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(p)) ** 2)))


def mape(y_true, y_pred_log):
    p = np.expm1(np.clip(np.asarray(y_pred_log, float), 0, None))
    m = y_true > 0
    return float(np.mean(np.abs(y_true[m] - p[m]) / y_true[m]) * 100) if m.sum() > 0 else np.nan


# ── Improvement 1: Cross-store lag feature ────────────────────────────────────

def add_cross_store_lag(df: pd.DataFrame, lag_days: int = 7) -> pd.DataFrame:
    """
    For each store-family-date, computes the mean log(sales+1) of the SAME
    family across ALL stores `lag_days` ago.

    Captures national demand shocks — product launches, national promotions,
    macroeconomic events — that affect all stores simultaneously and would
    otherwise only appear as noise in individual store-family lag features.

    Computation:
        cross_store_lag7[store, family, date] = mean(log_sales[all_stores, family, date-7])
    """
    df = df.copy()

    fam_daily = (
        df.groupby(['date', 'family'])['log_sales']
        .mean()
        .reset_index()
        .rename(columns={'log_sales': '_cross_mean'})
    )
    fam_daily['_merge_date'] = fam_daily['date'] + pd.Timedelta(days=lag_days)

    df = df.merge(
        fam_daily[['_merge_date', 'family', '_cross_mean']].rename(
            columns={'_merge_date': 'date'}),
        on=['date', 'family'],
        how='left',
    )
    df.rename(columns={'_cross_mean': f'cross_store_lag{lag_days}'}, inplace=True)
    return df


# ── Improvement 2: Per-family HGB ────────────────────────────────────────────

def train_per_family(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = 'log_sales',
    split_date: str = '2017-01-01',
    hgb_params: dict = None,
    verbose: bool = True,
) -> tuple:
    """
    Trains one HistGradientBoostingRegressor per product family.

    Why per-family?
    ---------------
    SCHOOL AND OFFICE SUPPLIES has a massive August spike (back-to-school).
    LIQUOR,WINE,BEER peaks sharply in December.
    GROCERY I is relatively flat with weekly seasonality dominating.

    A single global model fits all families simultaneously and compromises on
    all of them. Per-family models let each family's seasonality, zero-inflation
    rate, and price sensitivity have its own learned parameters.

    Returns
    -------
    models       : dict {family_name: fitted HGB}
    val_df       : validation set with 'pred_per_family' column
    family_rmsle : dict {family_name: val RMSLE}
    """
    if hgb_params is None:
        hgb_params = dict(
            max_iter=300, max_depth=7, learning_rate=0.05,
            min_samples_leaf=15, random_state=42,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        )

    SPLIT    = pd.Timestamp(split_date)
    train_df = df[df['date'] <  SPLIT].dropna(subset=feature_cols + [target_col])
    val_df   = df[df['date'] >= SPLIT].dropna(subset=feature_cols + [target_col]).copy()
    val_df['pred_per_family'] = np.nan

    models, family_rmsle = {}, {}

    for i, fam in enumerate(sorted(df['family'].unique())):
        tr_f = train_df[train_df['family'] == fam]
        vl_f = val_df[val_df['family'] == fam]

        if len(tr_f) < 50:
            if verbose:
                print(f"  [{i+1}] {fam}: skipped (< 50 rows)")
            continue

        hgb = HistGradientBoostingRegressor(**hgb_params)
        hgb.fit(tr_f[feature_cols].values.astype(np.float32),
                tr_f[target_col].values.astype(np.float32))
        models[fam] = hgb

        if len(vl_f) > 0:
            pred = hgb.predict(vl_f[feature_cols].values.astype(np.float32))
            val_df.loc[vl_f.index, 'pred_per_family'] = pred
            r = rmsle(vl_f['sales'].values, pred)
            family_rmsle[fam] = r
            if verbose:
                zp = (vl_f['sales'] == 0).mean() * 100
                print(f"  [{i+1:2d}] {fam:<35} RMSLE={r:.4f}  zero={zp:.0f}%")

    valid   = val_df['pred_per_family'].notna()
    overall = rmsle(val_df.loc[valid,'sales'].values,
                    val_df.loc[valid,'pred_per_family'].values)
    if verbose:
        print(f"\nPer-family HGB overall RMSLE: {overall:.4f}")

    return models, val_df, family_rmsle


# ── Improvement 3: Two-stage for high-zero families ──────────────────────────

def train_two_stage(
    df: pd.DataFrame,
    feature_cols: list,
    families: list = None,
    zero_threshold: float = 0.40,
    split_date: str = '2017-01-01',
    verbose: bool = True,
) -> tuple:
    """
    Two-stage model for intermittent demand.

    Stage 1: HistGradientBoostingClassifier → P(sales > 0 | features)
    Stage 2: HistGradientBoostingRegressor  → E[log(sales+1) | sales > 0, features]
    Combined: Stage2_pred × P(nonzero)

    The key insight: zero and non-zero sales have fundamentally different drivers.
    A product might be zero because: store is closed, item is out of stock, or
    there's genuinely no demand that day. The classifier learns these patterns
    separately from the amount model, which only sees positive-sales days.

    Families with 40%+ zero days where this is applied:
    BOOKS, MAGAZINES, BABY CARE, HOME CARE, LAWN AND GARDEN, etc.
    """
    SPLIT    = pd.Timestamp(split_date)
    train_df = df[df['date'] <  SPLIT].dropna(subset=feature_cols + ['log_sales', 'sales'])
    val_df   = df[df['date'] >= SPLIT].dropna(subset=feature_cols + ['log_sales', 'sales']).copy()
    val_df['pred_two_stage'] = np.nan

    # Auto-select high-zero families
    if families is None:
        zero_rates = train_df.groupby('family')['sales'].apply(lambda x: (x == 0).mean())
        families   = zero_rates[zero_rates >= zero_threshold].index.tolist()
        if verbose:
            print(f"Auto-selected {len(families)} high-zero families (threshold={zero_threshold:.0%})")

    stage_results = {}

    for fam in families:
        tr_f = train_df[train_df['family'] == fam]
        vl_f = val_df[val_df['family'] == fam]
        if len(tr_f) < 50 or len(vl_f) == 0:
            continue

        Xtr     = tr_f[feature_cols].values.astype(np.float32)
        ytr_log = tr_f['log_sales'].values.astype(np.float32)
        ytr_bin = (tr_f['sales'].values > 0).astype(int)
        Xvl     = vl_f[feature_cols].values.astype(np.float32)
        yraw    = vl_f['sales'].values

        # Stage 1: classifier
        clf = HistGradientBoostingClassifier(
            max_iter=200, max_depth=5, learning_rate=0.05,
            min_samples_leaf=10, random_state=42,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
        )
        clf.fit(Xtr, ytr_bin)
        prob_nonzero = clf.predict_proba(Xvl)[:, 1]

        # Stage 2: regressor on non-zero rows only
        nz = ytr_bin == 1
        if nz.sum() >= 30:
            reg = HistGradientBoostingRegressor(
                max_iter=200, max_depth=6, learning_rate=0.05,
                min_samples_leaf=8, random_state=42,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
            )
            reg.fit(Xtr[nz], ytr_log[nz])
            pred_amt = reg.predict(Xvl)
        else:
            hgb = HistGradientBoostingRegressor(
                max_iter=150, max_depth=5, random_state=42)
            hgb.fit(Xtr, ytr_log)
            pred_amt = hgb.predict(Xvl)

        combined = pred_amt * prob_nonzero
        r = rmsle(yraw, combined)
        stage_results[fam] = r
        val_df.loc[vl_f.index, 'pred_two_stage'] = combined

        if verbose:
            zp = (yraw == 0).mean() * 100
            print(f"  {fam:<35} RMSLE={r:.4f}  zero={zp:.0f}%")

    return val_df, stage_results


# ── Full pipeline ─────────────────────────────────────────────────────────────

def build_improved_pipeline(
    df: pd.DataFrame,
    feature_cols: list,
    baseline_rmsle: float = 0.4833,
    split_date: str = '2017-01-01',
    output_dir: str = 'results',
    verbose: bool = True,
) -> dict:
    """
    Runs all three improvements in sequence and saves results.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Adding cross-store lag feature")
    print("=" * 60)
    df = add_cross_store_lag(df, lag_days=7)
    feat_ext = feature_cols + ['cross_store_lag7']

    print("\n" + "=" * 60)
    print("STEP 2: Per-family HGB models")
    print("=" * 60)
    models, val_df, fam_rmsle = train_per_family(
        df, feat_ext, split_date=split_date, verbose=verbose)

    valid  = val_df['pred_per_family'].notna()
    r_pf   = rmsle(val_df.loc[valid,'sales'].values,
                   val_df.loc[valid,'pred_per_family'].values)

    print("\n" + "=" * 60)
    print("STEP 3: Two-stage for high-zero families")
    print("=" * 60)
    val_df2, stage_res = train_two_stage(
        df, feat_ext, split_date=split_date, verbose=verbose)

    # Merge two-stage predictions
    val_df['pred_two_stage'] = val_df2.get('pred_two_stage', np.nan)
    val_df['pred_final']     = val_df['pred_per_family'].copy()
    ts_mask = val_df['pred_two_stage'].notna()
    val_df.loc[ts_mask, 'pred_final'] = val_df.loc[ts_mask, 'pred_two_stage']

    valid2  = val_df['pred_final'].notna()
    r_final = rmsle(val_df.loc[valid2,'sales'].values,
                    val_df.loc[valid2,'pred_final'].values)

    # Save
    val_df[['date','store_nbr','family','sales','pred_final']].to_csv(
        f'{output_dir}/val_predictions_improved.csv', index=False)

    results = {
        'baseline_global_HGB':    baseline_rmsle,
        'per_family_HGB':         round(r_pf, 4),
        'per_family_plus_2stage': round(r_final, 4),
        'improvement_pct':        round((baseline_rmsle - r_final) / baseline_rmsle * 100, 1),
        'family_rmsle':           {k: round(v, 4) for k, v in fam_rmsle.items()},
    }
    with open(f'{output_dir}/improved_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"  Baseline global HGB:        {baseline_rmsle:.4f}")
    print(f"  Per-family HGB:             {r_pf:.4f}")
    print(f"  Per-family + 2-stage:       {r_final:.4f}")
    print(f"  Total improvement:         {results['improvement_pct']:.1f}% RMSLE reduction")
    print("=" * 60)

    return results


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, 'src')
    from features import (build_oil_series, build_holiday_lookups,
                          build_features, FEATURE_COLS)
    from sklearn.preprocessing import LabelEncoder

    CSV_DIR = 'C:/Users/harsh/Desktop/projects/Time_series/ecuador_sales_forecasting/ecuador_project/Data'
    train    = pd.read_csv(f'{CSV_DIR}/train.csv',           parse_dates=['date'])
    stores   = pd.read_csv(f'{CSV_DIR}/stores.csv')
    oil      = pd.read_csv(f'{CSV_DIR}/oil.csv',             parse_dates=['date'])
    holidays = pd.read_csv(f'{CSV_DIR}/holidays_events.csv', parse_dates=['date'])
    txn      = pd.read_csv(f'{CSV_DIR}/transactions.csv',    parse_dates=['date'])

    train = train.merge(stores, on='store_nbr', how='left')
    le    = LabelEncoder()
    train['family_enc'] = le.fit_transform(train['family'])

    oil_full = build_oil_series(oil, train['date'].min(), train['date'].max())
    lookups  = build_holiday_lookups(holidays)

    print("Building features (2-3 min)...")
    df = build_features(train, oil_full, lookups, txn, is_train=True)

    build_improved_pipeline(
        df, FEATURE_COLS,
        baseline_rmsle=0.4833,
        split_date='2017-01-01',
        output_dir='results',
    )
