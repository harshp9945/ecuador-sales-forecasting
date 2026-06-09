"""
app.py — Streamlit dashboard for Ecuador Retail Sales Forecasting.
Run: streamlit run src/app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import json, os

st.set_page_config(page_title='Ecuador Sales Forecasting', page_icon='📈',
                   layout='wide', initial_sidebar_state='expanded')

st.markdown("""
<style>
    .main{padding:1.5rem 2rem}.block-container{max-width:1200px}
    #MainMenu,footer,header{visibility:hidden}
    .metric-card{background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px 20px;text-align:center}
    .metric-val{font-size:28px;font-weight:600;color:#1E40AF}
    .metric-lbl{font-size:13px;color:#64748B;margin-top:4px}
    @media(prefers-color-scheme:dark){
        .metric-card{background:#1E293B;border-color:#334155}
        .metric-val{color:#60A5FA}.metric-lbl{color:#94A3B8}}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    p1='results/val_predictions.csv'; p2='results/val_predictions_improved.csv'
    p3='results/feature_importance.csv'; p4='results/model_results.json'
    pred   = pd.read_csv(p1, parse_dates=['date']) if os.path.exists(p1) else None
    imp    = pd.read_csv(p2, parse_dates=['date']) if os.path.exists(p2) else None
    fi     = pd.read_csv(p3) if os.path.exists(p3) else None
    res    = json.load(open(p4)) if os.path.exists(p4) else {}
    return pred, imp, fi, res

pred_df, imp_df, fi_df, results = load_data()

def rmsle_v(yt,yp): p=np.clip(yp,0,None); return float(np.sqrt(np.mean((np.log1p(yt)-np.log1p(p))**2)))
def mape_v(yt,yp):
    p=np.clip(yp,0,None); m=yt>0
    return float(np.mean(np.abs(yt[m]-p[m])/yt[m])*100) if m.sum()>0 else np.nan

with st.sidebar:
    st.markdown('## Ecuador Sales Forecasting')
    st.markdown('Corporación Favorita · 2013–2017')
    st.markdown('---')
    stores   = sorted(pred_df['store_nbr'].unique()) if pred_df is not None else list(range(1,55))
    families = sorted(pred_df['family'].unique())    if pred_df is not None else ['GROCERY I']
    store    = st.selectbox('Store', stores)
    family   = st.selectbox('Family', families)
    model_col= st.selectbox('Baseline model',
        ['pred_hgb','pred_ensemble','pred_rf','pred_ridge','pred_naive'],
        format_func=lambda x: {'pred_hgb':'HGB','pred_ensemble':'Ensemble',
                                'pred_rf':'Random Forest','pred_ridge':'Ridge',
                                'pred_naive':'Naive'}[x])
    st.markdown('---')
    st.markdown('### Benchmark')
    if results:
        for n,r in sorted(results.items(),key=lambda x:x[1]['RMSLE']):
            best = n in ['HGB','Ensemble (HGB+RF)']
            st.markdown(f'<span style="font-size:13px;color:{"#1E40AF" if best else "#64748B"}">'
                        f'<b>{n}</b> RMSLE {r["RMSLE"]:.4f}</span>', unsafe_allow_html=True)
    st.markdown('---')
    st.markdown('**Data:** [Kaggle Competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)')

st.markdown(f'## Store {store} — {family}')
st.markdown('Validation: Jan – Aug 2017')

if pred_df is None:
    st.warning('Run `python src/train_models.py` first.')
    st.stop()

sub = pred_df[(pred_df['store_nbr']==store)&(pred_df['family']==family)].copy()
if len(sub)==0:
    st.warning(f'No data for Store {store} + {family}. Try different selection.'); st.stop()

c1,c2,c3,c4 = st.columns(4)
ys,yp = sub['sales'].values, sub[model_col].values
for col,val,lbl in [
    (c1,f'{rmsle_v(ys,yp):.4f}','RMSLE'),
    (c2,f'{mape_v(ys,yp):.1f}%','MAPE'),
    (c3,f'{(sub["sales"]==0).mean()*100:.0f}%','Zero-sales days'),
    (c4,f'{sub["sales"].mean():,.0f}','Avg daily sales'),
]:
    col.markdown(f'<div class="metric-card"><div class="metric-val">{val}</div>'
                 f'<div class="metric-lbl">{lbl}</div></div>', unsafe_allow_html=True)

st.markdown('')
fig,ax=plt.subplots(figsize=(14,5))
ax.plot(sub.date, sub.sales, color='#1F2937', lw=2, label='Actual', zorder=5)
ax.plot(sub.date, sub[model_col], color='#2563EB', lw=1.8, linestyle='--',
        label={'pred_hgb':'HGB','pred_ensemble':'Ensemble','pred_rf':'RF',
               'pred_ridge':'Ridge','pred_naive':'Naive'}[model_col])
if imp_df is not None:
    sub_imp = imp_df[(imp_df['store_nbr']==store)&(imp_df['family']==family)]
    if len(sub_imp)>0:
        ax.plot(sub_imp.date, sub_imp.pred_final, color='#7C3AED', lw=1.8,
                linestyle='-.', label='Improved (per-family)')
ax.fill_between(sub.date, sub.sales*0.85, sub.sales*1.15, alpha=0.07, color='#1F2937', label='±15%')
ax.set_title(f'Store {store} — {family}', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Date'); ax.set_ylabel('Daily Sales')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_:f'{x:,.0f}'))
ax.legend(fontsize=10); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
st.pyplot(fig); plt.close()

if fi_df is not None:
    st.markdown('---'); st.markdown('### Feature Importance (Random Forest)')
    t15=fi_df.head(15)
    fig2,ax2=plt.subplots(figsize=(9,5))
    cfi=['#1D4ED8' if i<5 else '#60A5FA' if i<10 else '#BFDBFE' for i in range(len(t15))]
    ax2.barh(t15.feature[::-1], t15.importance[::-1]*100, color=cfi[::-1], edgecolor='none', height=0.65)
    ax2.set_xlabel('Importance (%)'); ax2.set_title('Top 15 Features', fontweight='bold')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    st.pyplot(fig2); plt.close()

st.markdown('---')
csv = sub.to_csv(index=False).encode('utf-8')
st.download_button('Download CSV', csv,
    f'forecast_store{store}_{family.replace(" ","_").lower()}.csv', 'text/csv')

if results:
    st.markdown('---'); st.markdown('### Model Comparison')
    rows=[{'Model':n,'RMSLE':r['RMSLE'],'MAPE (%)':r['MAPE']} for n,r in sorted(results.items(),key=lambda x:x[1]['RMSLE'])]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
