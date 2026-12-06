import csv,json,shutil
from pathlib import Path
from datetime import datetime
import numpy as np
R=Path.cwd(); target=R/'Data/1118_ferina/4'; source=R/'Data/TopView/TRIAL_Color_black_Size_4cm_20261126_142105_184302/grasp_segments'
stamp=datetime.now().strftime('%Y%m%d_%H%M%S'); report=R/'Report'/('Ferina_4_Top200_'+stamp);report.mkdir(parents=True)
folders=sorted([p for base in (target,source) for p in base.iterdir() if p.is_dir() and p.name.startswith('2026') and (p/'camera.csv').exists()])
assert len({p.name for p in folders})==len(folders),'Duplicate trial IDs'
grid=np.linspace(.15,1,300); curves=[];records=[]
for p in folders:
 with (p/'camera.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
 curve=np.full(300,np.nan); error=''
 try:
  d=np.array([float(r['index_mcp_object_distance_mm']) for r in rows]);a=np.array([float(r['finger_width_mm']) for r in rows]);assert np.isfinite(d[0]) and d[0]>0
  x=d/d[0];mask=np.isfinite(x)&np.isfinite(a);x=x[mask];a=a[mask];idx=np.argsort(x);x=x[idx];a=a[idx];ux,inv=np.unique(x,return_inverse=True);ay=np.bincount(inv,weights=a)/np.bincount(inv)
  assert len(ux)>1
  curve=np.interp(grid,ux,ay,left=np.nan,right=np.nan)
 except Exception as e:error=str(e) or type(e).__name__
 curves.append(curve);records.append(dict(trial=p.name,source=str(p),origin='existing_4' if p.parent==target else 'new_40mm',frames=len(rows),error=error))
ref=np.nanmean(curves,axis=0)
for rec,y in zip(records,curves):
 mask=np.isfinite(y)&np.isfinite(ref);den=np.sum((y[mask]-np.mean(y[mask]))**2) if mask.any() else 0
 rec['r2']=float(1-np.sum((y[mask]-ref[mask])**2)/den) if mask.sum()>=30 and den>1e-9 else None
records.sort(key=lambda r:r['r2'] if r['r2'] is not None else -float('inf'),reverse=True)
assert sum(r['r2'] is not None for r in records)>=200
backup=target/'backup'/('r2_top200_'+stamp)
for i,r in enumerate(records):
 r['rank']=i+1;r['selected']=i<200;r['destination']=str(target/r['trial'] if i<200 else backup/r['trial'])
 src=Path(r['source']);dst=Path(r['destination']);assert src.resolve().is_relative_to(R.resolve()) and dst.resolve().is_relative_to(target.resolve());assert src==dst or not dst.exists()
def save(name,data):
 with (report/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(data)
save('all_ranked.csv',records);save('selected_top200.csv',records[:200]);save('excluded_top200.csv',records[200:])
(report/'method.json').write_text(json.dumps(dict(metric='Curve consistency R2, not model prediction',reference='Mean of all combined direct trials, includes trial itself, fixed before selection',grid=[.15,1,300],normalization='MCP-object distance divided by first distance; aperture in mm',excluded=['backup','review_segments']),indent=2),encoding='utf-8')
backup.mkdir(parents=True)
for r in records:
 src=Path(r['source']);dst=Path(r['destination'])
 if src!=dst:src.rename(dst)
 assert dst.is_dir() and (dst/'camera.csv').exists()
assert len([p for p in target.iterdir() if p.is_dir() and p.name.startswith('2026') and (p/'camera.csv').exists()])==200
summary=dict(total=len(records),selected=200,selected_existing=sum(r['origin']=='existing_4' for r in records[:200]),selected_new=sum(r['origin']=='new_40mm' for r in records[:200]),backup_count=len(records)-200,cutoff=records[199]['r2'],selected_mean=float(np.mean([r['r2'] for r in records[:200]])),backup=str(backup),report=str(report))
(report/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');(backup/'selection_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
