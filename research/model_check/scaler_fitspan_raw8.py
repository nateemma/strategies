"""057 XI 1.2.0 retroactive record for saved_data/main_scaler_fwdmae_raw8.pkl (2026-11-18): which pair x expanding end date
best reproduces the saved scaler. PYTHONPATH=.:evaluation ../../.venv/bin/python research/model_check/scaler_fitspan_raw8.py"""
import json, pickle
import numpy as np, pandas as pd
from sklearn.preprocessing import RobustScaler
import research.model_check.adapters.nnnc as N
cls=[getattr(N,k) for k in dir(N) if k.endswith('Adapter') and getattr(getattr(N,k),'name','')=='nnnc'][0]
a=cls(); plan=json.load(open('evaluation/folds/plan_cs_gbr.json'))
sc=pickle.load(open('saved_data/main_scaler_fwdmae_raw8.pkl','rb')); cols=list(sc.feature_names_in_)
a._input_columns(plan)
best=[]
for pair in a.pairs(plan):
    a._frame(pair); u=a._unscaled[pair]
    x=u[cols].replace([np.inf,-np.inf],0).fillna(0); d=pd.to_datetime(u['date'],utc=True)
    for start in sorted({d.iloc[0].normalize(), pd.Timestamp('2021-01-01',tz='UTC')}):
        for end in pd.date_range('2021-06-01','2026-10-07',freq='MS',tz='UTC'):
            m=(d>=start)&(d<end)
            if m.sum()<2000: continue
            r=RobustScaler().fit(x[m])
            dist=float(np.mean(np.abs(np.log(np.maximum(r.scale_,1e-12)/np.maximum(sc.scale_,1e-12)))) + np.mean(np.abs(r.center_-sc.center_)/sc.scale_))
            best.append((dist,pair,str(start.date()),str(end.date()),int(m.sum()),r.scale_[cols.index('log_oc')]))
best.sort()
for b in best[:8]: print(b)
print('saved log_oc scale', sc.scale_[cols.index('log_oc')], 'centre', dict(zip(cols,np.round(sc.center_,6))), 'scale', dict(zip(cols,np.round(sc.scale_,6))))
json.dump({'top':best[:20]}, open('research/model_check/scaler_fitspan_raw8.json','w'), default=str)
