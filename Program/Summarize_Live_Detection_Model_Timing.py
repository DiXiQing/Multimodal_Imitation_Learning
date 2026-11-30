import csv,numpy as np
from pathlib import Path
configs=[(Path('Data/1101_D/Realtime/LSTM_Best_3'),'selected81_updated_metrics.csv','cube_mm'),(Path('Data/1115_Song/Realtime'),'Combined_81/per_trial_metrics.csv','size_mm')]
vals={k:[] for k in ['Function','MLP (5 frames)','LSTM (Full)']};trials=0;details=[]
for base,file,sizekey in configs:
 rr=list(csv.DictReader((base/file).open(encoding='utf-8-sig')))
 for m in rr:
  if m['model']!='Function' or m.get('source')=='Replay':continue
  p=base/str(int(m[sizekey])//10)/m['trial']/'predictions.csv'
  if not p.exists():
   matches=list(base.rglob(m['trial']+'/predictions.csv'));assert len(matches)==1;p=matches[0]
  rs=list(csv.DictReader(p.open(encoding='utf-8-sig')));trials+=1
  for r in rs:
   if not all(r.get(k,'').lower() in ['true','1'] for k in ['valid','common_valid']):continue
   keys=['detection_ms','function_ms','mlp_5f_ms','lstm_full_ms']
   try:a=[float(r[k]) for k in keys]
   except (ValueError,KeyError):continue
   if not np.isfinite(a).all():continue
   for key,v in zip(vals,a[1:]):
    vals[key].append(a[0]+v);details.append(dict(model=key,total_ms=a[0]+v,detection_ms=a[0],inference_ms=v,trial=m['trial'],frame=r['frame'],file=str(p)))
out=Path('Report/Processing_Time_20261130');rows=[]
for key,v in vals.items():
 a=np.array(v);rows.append({'Model':key,'Mean [ms]':a.mean(),'SD [ms]':a.std(ddof=1),'Maximum [ms]':a.max(),'Frames':len(a)})
with (out/'detection_plus_model_live_timing.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('trials',trials)
for r in rows:print(r)

for key in vals:
 top=sorted([r for r in details if r['model']==key],key=lambda r:-r['total_ms'])[:3]
 print(top)
 a=np.array(vals[key]);print('percentiles',key,np.percentile(a,[50,95,99]),'above33.3',sum(a>33.3))
