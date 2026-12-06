import csv,json
from pathlib import Path
import numpy as np
R=Path.cwd();base=R/'Data/1118_ferina/4';g=np.linspace(.15,1,300)
def curve(p):
 with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 d=np.array([float(r['index_mcp_object_distance_mm']) for r in rows]);a=np.array([float(r['finger_width_mm']) for r in rows]);x=d/d[0];m=np.isfinite(x)&np.isfinite(a);x=x[m];a=a[m];idx=np.argsort(x);x=x[idx];a=a[idx];u,inv=np.unique(x,return_inverse=True);v=np.bincount(inv,weights=a)/np.bincount(inv);return np.interp(g,u,v,left=np.nan,right=np.nan)
ref=np.nanmean([curve(p) for p in base.glob('2026*/camera.csv')],axis=0)
def score(p):
 y=curve(p);m=np.isfinite(y)&np.isfinite(ref);den=np.sum((y[m]-y[m].mean())**2);return float(1-np.sum((y[m]-ref[m])**2)/den) if m.sum()>=30 and den>1e-9 else None
current=[dict(trial=p.parent.name,r2=score(p)) for p in base.glob('2026*/camera.csv')];threshold=min(r['r2'] for r in current if r['r2'] is not None);out=[]
for p in (base/'backup').rglob('camera.csv'):
 try:
  trial=next((a.name for a in [p.parent,*p.parents] if a.name.startswith('2026') and len(a.name)==15),p.parent.name)
  out.append(dict(trial=trial,r2=score(p),path=str(p.parent),current_same_id=(base/trial).is_dir()))
 except Exception:pass
out.sort(key=lambda r:r['r2'] if r['r2'] is not None else -float('inf'),reverse=True)
report=R/'Report/Ferina_Current_Diversity_20261202/backup_40mm_comparison.json';report.write_text(json.dumps(dict(threshold=threshold,current_lowest=sorted(current,key=lambda r:r['r2'])[:8],backup=out),indent=2),encoding='utf-8')
better=[r for r in out if r['r2'] is not None and r['r2']>threshold];print(json.dumps(dict(threshold=threshold,backup_versions=len(out),better_versions=len(better),better_unique_ids=len(set(r['trial'] for r in better)),better_not_current_ids=len(set(r['trial'] for r in better if not r['current_same_id'])),top=[r for r in better if not r['current_same_id']]),indent=2))

