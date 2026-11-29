import csv,json,numpy as np
from pathlib import Path
sources=[('Participant 1 (D1)','Data/1101_D_PreAction15/Result/Joint_Three_Models_LinearFit5_CurrentV_CV5_20261123_153838/oof_per_trial_metrics.csv'),('Participant 2 (Song)','Data/1115_Song/Result/Joint_Three_Models_LinearFit5_CurrentV_CV5_20261123_153753/oof_per_trial_metrics.csv')]
summary=[]
for participant,path in sources:
 rows=list(csv.DictReader(open(path,encoding='utf-8-sig')))
 for size in [2,3,4]:
  for model in ['Function','MLP 5f','LSTM Full']:
   sub=[r for r in rows if float(r['size_cm'])==size and r['model']==model]
   if not sub:
    print('models',sorted(set(r['model'] for r in rows)));raise ValueError(model)
   assert len(sub)==200 and len(set(r['trial'] for r in sub))==200
   vals=[]
   for metric in ['mae_mm','rmse_mm','r2']:
    a=np.array([float(r[metric]) for r in sub]);assert np.isfinite(a).all();vals.extend([float(np.mean(a)),float(np.std(a,ddof=1))])
   summary.append([participant,size*10,model,200,*vals])
Path('outputs/cube_size_results_20261129/results.json').write_text(json.dumps(dict(rows=summary,sources=sources),ensure_ascii=False),encoding='utf-8')
print(summary[:3])
