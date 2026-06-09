"""
train_models.py — Baseline model training and evaluation.
Trains Naive, Ridge, Random Forest, HGB, and Ensemble.
Run: python src/train_models.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
import json, os, sys
sys.path.insert(0, 'src')

def rmsle(y_true, yp):
    p=np.expm1(np.clip(np.asarray(yp,float),0,None))
    return float(np.sqrt(np.mean((np.log1p(y_true)-np.log1p(p))**2)))
def mape(y_true, yp):
    p=np.expm1(np.clip(np.asarray(yp,float),0,None)); m=y_true>0
    return float(np.mean(np.abs(y_true[m]-p[m])/y_true[m])*100) if m.sum()>0 else np.nan

def train_and_evaluate(df, feature_cols, target='log_sales', split_date='2017-01-01', output_dir='results'):
    os.makedirs(output_dir, exist_ok=True)
    SPLIT  = pd.Timestamp(split_date)
    trd    = df[df['date']<SPLIT].dropna(subset=feature_cols+[target])
    vld    = df[df['date']>=SPLIT].dropna(subset=feature_cols+[target])
    print(f"Train: {len(trd):,}  Val: {len(vld):,}")
    Xtr=trd[feature_cols].values.astype(np.float32); ytr=trd[target].values.astype(np.float32)
    Xvl=vld[feature_cols].values.astype(np.float32); yraw=vld['sales'].values
    res={}; preds=vld[['date','store_nbr','family','sales']].copy()

    naive=vld['lag_7'].fillna(0).values; preds['pred_naive']=np.expm1(naive)
    res['Naive (lag_7)']={'RMSLE':round(rmsle(yraw,naive),4),'MAPE':round(mape(yraw,naive),2)}

    sc=StandardScaler(); ridge=Ridge(alpha=10)
    ridge.fit(sc.fit_transform(Xtr),ytr); rp=ridge.predict(sc.transform(Xvl))
    preds['pred_ridge']=np.expm1(rp)
    res['Ridge']={'RMSLE':round(rmsle(yraw,rp),4),'MAPE':round(mape(yraw,rp),2)}

    rf=RandomForestRegressor(n_estimators=100,max_depth=12,min_samples_leaf=10,n_jobs=-1,random_state=42)
    rf.fit(Xtr,ytr); rfp=rf.predict(Xvl); preds['pred_rf']=np.expm1(rfp)
    res['Random Forest']={'RMSLE':round(rmsle(yraw,rfp),4),'MAPE':round(mape(yraw,rfp),2)}

    hgb=HistGradientBoostingRegressor(max_iter=300,max_depth=7,learning_rate=0.05,
        min_samples_leaf=15,random_state=42,early_stopping=True,
        validation_fraction=0.1,n_iter_no_change=20)
    hgb.fit(Xtr,ytr); hp=hgb.predict(Xvl); preds['pred_hgb']=np.expm1(hp)
    res['HGB']={'RMSLE':round(rmsle(yraw,hp),4),'MAPE':round(mape(yraw,hp),2)}

    best_r,best_w=999,0.65
    for w in np.arange(0.5,0.9,0.05):
        r=rmsle(yraw,w*hp+(1-w)*rfp)
        if r<best_r: best_r,best_w=r,w
    ep=best_w*hp+(1-best_w)*rfp; preds['pred_ensemble']=np.expm1(ep)
    res['Ensemble (HGB+RF)']={'RMSLE':round(rmsle(yraw,ep),4),'MAPE':round(mape(yraw,ep),2),'hgb_wt':round(best_w,2)}

    preds.to_csv(f'{output_dir}/val_predictions.csv',index=False)
    with open(f'{output_dir}/model_results.json','w') as f: json.dump(res,f,indent=2)
    fi=pd.DataFrame({'feature':feature_cols,'importance':rf.feature_importances_}).sort_values('importance',ascending=False)
    fi.to_csv(f'{output_dir}/feature_importance.csv',index=False)

    print(f"\n{'='*55}")
    print(f"  {'Model':<24} {'RMSLE':>8}  {'MAPE':>8}")
    print(f"  {'-'*50}")
    for n,r in sorted(res.items(),key=lambda x:x[1]['RMSLE']):
        print(f"  {n:<24} {r['RMSLE']:>8.4f}  {r['MAPE']:>7.2f}%")
    print(f"{'='*55}")
    return res

if __name__ == '__main__':
    from features import build_oil_series, build_holiday_lookups, build_features, FEATURE_COLS
    CSV_DIR='data'
    train    = pd.read_csv(f'{CSV_DIR}/train.csv',           parse_dates=['date'])
    stores   = pd.read_csv(f'{CSV_DIR}/stores.csv')
    oil      = pd.read_csv(f'{CSV_DIR}/oil.csv',             parse_dates=['date'])
    holidays = pd.read_csv(f'{CSV_DIR}/holidays_events.csv', parse_dates=['date'])
    txn      = pd.read_csv(f'{CSV_DIR}/transactions.csv',    parse_dates=['date'])
    train    = train.merge(stores, on='store_nbr', how='left')
    le       = LabelEncoder(); train['family_enc']=le.fit_transform(train['family'])
    oil_full = build_oil_series(oil,train.date.min(),train.date.max())
    lookups  = build_holiday_lookups(holidays)
    print("Building features..."); df=build_features(train,oil_full,lookups,txn,is_train=True)
    train_and_evaluate(df,FEATURE_COLS)
