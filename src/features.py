"""
features.py — Feature engineering pipeline for Ecuador Retail Sales Forecasting.
39 features across 9 groups. See README for full feature table.
"""
import numpy as np
import pandas as pd

def build_oil_series(oil_df, start_date, end_date):
    date_range = pd.date_range(start_date, end_date)
    oil_full   = oil_df.set_index('date').reindex(date_range)
    oil_full['dcoilwtico'] = oil_full['dcoilwtico'].ffill().bfill()
    return oil_full.reset_index().rename(columns={'index':'date'})

def build_holiday_lookups(holidays_df):
    active = holidays_df[~holidays_df['transferred']]
    return {
        'national': set(active[active['locale']=='National']['date']),
        'regional': active[active['locale']=='Regional'][['date','locale_name']].rename(
            columns={'locale_name':'state'}).groupby('state')['date'].apply(set).to_dict(),
        'local':    active[active['locale']=='Local'][['date','locale_name']].rename(
            columns={'locale_name':'city'}).groupby('city')['date'].apply(set).to_dict(),
        'events':   set(active[active['type']=='Event']['date']),
        'bridge':   set(active[active['type']=='Bridge']['date']),
    }

def build_features(df, oil_full, lookups, txn_df, is_train=True, store_type_map=None):
    if store_type_map is None:
        store_type_map = {'A':0,'B':1,'C':2,'D':3,'E':4}
    df = df.copy().sort_values(['store_nbr','family','date']).reset_index(drop=True)

    df['dow']          = df['date'].dt.dayofweek
    df['month']        = df['date'].dt.month
    df['year']         = df['date'].dt.year
    df['day_of_month'] = df['date'].dt.day
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    df['quarter']      = df['date'].dt.quarter
    df['is_weekend']   = (df['dow']>=5).astype(int)
    df['dow_sin']      = np.sin(2*np.pi*df['dow']/7)
    df['dow_cos']      = np.cos(2*np.pi*df['dow']/7)
    df['month_sin']    = np.sin(2*np.pi*df['month']/12)
    df['month_cos']    = np.cos(2*np.pi*df['month']/12)
    ld = df['date'].dt.days_in_month
    df['is_payday']      = ((df['day_of_month']==15)|(df['day_of_month']==ld)).astype(int)
    df['days_to_payday'] = np.minimum(np.abs(df['day_of_month']-15),np.abs(df['day_of_month']-ld)).clip(0,15)

    df['is_national_holiday'] = df['date'].isin(lookups['national']).astype(int)
    df['is_event']            = df['date'].isin(lookups['events']).astype(int)
    df['is_bridge']           = df['date'].isin(lookups['bridge']).astype(int)
    df['is_regional_holiday'] = df.apply(lambda r: int(r['date'] in lookups['regional'].get(r['state'],set())), axis=1)
    df['is_local_holiday']    = df.apply(lambda r: int(r['date'] in lookups['local'].get(r['city'],set())), axis=1)
    df['is_any_holiday']      = (df['is_national_holiday']|df['is_regional_holiday']|df['is_local_holiday']).astype(int)

    df = df.merge(oil_full[['date','dcoilwtico']], on='date', how='left')
    df['oil_price'] = df['dcoilwtico'].ffill().bfill()
    df['oil_lag7']  = df.groupby(['store_nbr','family'])['oil_price'].shift(7)
    df.drop(columns=['dcoilwtico'], inplace=True)

    df['promo_lag1'] = df.groupby(['store_nbr','family'])['onpromotion'].shift(1).fillna(0)
    df['promo_lag7'] = df.groupby(['store_nbr','family'])['onpromotion'].shift(7).fillna(0)
    df['type_enc']   = df['type'].map(store_type_map)

    txn_daily = txn_df.groupby(['date','store_nbr'])['transactions'].sum().reset_index()
    df = df.merge(txn_daily, on=['date','store_nbr'], how='left')
    df['txn_lag7'] = df.groupby('store_nbr')['transactions'].shift(7)
    df = df.drop(columns=['transactions'])

    if is_train:
        df['log_sales'] = np.log1p(df['sales'])
        for lag in [1,7,14,28,35]:
            df[f'lag_{lag}'] = df.groupby(['store_nbr','family'])['log_sales'].shift(lag)
        for w in [7,14,28]:
            g = df.groupby(['store_nbr','family'])['log_sales']
            df[f'roll_mean_{w}'] = g.transform(lambda x: x.shift(1).rolling(w,min_periods=1).mean())
            df[f'roll_std_{w}']  = g.transform(lambda x: x.shift(1).rolling(w,min_periods=1).std())
        df['lag_364'] = df.groupby(['store_nbr','family'])['log_sales'].shift(364)

    return df

FEATURE_COLS = [
    'store_nbr','onpromotion','cluster','type_enc','family_enc',
    'dow','month','year','day_of_month','week_of_year','quarter',
    'is_weekend','dow_sin','dow_cos','month_sin','month_cos',
    'is_payday','days_to_payday',
    'is_national_holiday','is_regional_holiday','is_local_holiday',
    'is_any_holiday','is_event','is_bridge',
    'oil_price','oil_lag7','promo_lag1','promo_lag7',
    'lag_1','lag_7','lag_14','lag_28','lag_35',
    'roll_mean_7','roll_std_7','roll_mean_14','roll_mean_28','lag_364',
]
