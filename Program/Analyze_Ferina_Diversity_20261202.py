import csv,json
from pathlib import Path
import numpy as np
R=Path.cwd(); out=R/'Report/Ferina_Current_Diversity_20261202';out.mkdir(exist_ok=True,parents=True)
summary=[];detail={}
for size in (2,3,4):
 curves=[];recs=[];g=np.linspace(.15,1,300)
 for p in sorted((R/f'Data/1118_ferina/{size}').glob('2026*')):
  if not (p/'camera.csv').is_file():continue
  with (p/'camera.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  a=np.array([float(r['finger_width_mm']) for r in rows]);d=np.array([float(r['index_mcp_object_distance_mm']) for r in rows]);t=np.array([float(r['t_camera']) for r in rows]);x=d/d[0];mask=np.isfinite(x)&np.isfinite(a);xx=x[mask];aa=a[mask];idx=np.argsort(xx);xx=xx[idx];aa=aa[idx];ux,inv=np.unique(xx,return_inverse=True);ay=np.bincount(inv,weights=aa)/np.bincount(inv);y=np.interp(g,ux,ay,left=np.nan,right=np.nan) if len(ux)>1 else np.full(300,np.nan)
  curves.append(y);recs.append(dict(trial=p.name,peak=float(np.nanmax(a)),duration=float(t[-1]-t[0])))
 ref=np.nanmean(curves,axis=0)
 for rec,y in zip(recs,curves):
  m=np.isfinite(y)&np.isfinite(ref);den=np.sum((y[m]-np.mean(y[m]))**2) if m.any() else 0;rec['r2']=float(1-np.sum((y[m]-ref[m])**2)/den) if m.sum()>=30 and den>1e-9 else None
 vals=np.array([r['r2'] for r in recs if r['r2'] is not None]);peaks=[r['peak'] for r in recs];dur=[r['duration'] for r in recs]
 row=dict(size_mm=size*10,n=len(recs),valid=len(vals),r2_mean=float(vals.mean()),r2_sd=float(vals.std(ddof=1)),r2_median=float(np.median(vals)),r2_min=float(vals.min()),r2_max=float(vals.max()),r2_q1=float(np.quantile(vals,.25)),r2_q3=float(np.quantile(vals,.75)),negative=int((vals<0).sum()),below_05=int((vals<.5).sum()),ge_08=int((vals>=.8).sum()),peak_mean=float(np.mean(peaks)),peak_sd=float(np.std(peaks,ddof=1)),duration_mean=float(np.mean(dur)),duration_sd=float(np.std(dur,ddof=1)))
 summary.append(row);detail[str(size)]=recs
(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');(out/'trials.json').write_text(json.dumps(detail,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
