from pathlib import Path
import csv,json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
R=Path.cwd();base=R/'Data/1118_ferina/4';source=R/'ferina_40mm_';g=np.linspace(.15,1,300)
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 d=np.array([float(r['index_mcp_object_distance_mm']) for r in rows]);a=np.array([float(r['finger_width_mm']) for r in rows]);t=np.array([float(r['t_camera']) for r in rows]);assert len(rows)>5 and np.all(np.diff(t)>0) and d[0]>0
 x=d/d[0];mask=np.isfinite(x)&np.isfinite(a);x=x[mask];a=a[mask];idx=np.argsort(x);x=x[idx];a=a[idx];u,inv=np.unique(x,return_inverse=True);v=np.bincount(inv,weights=a)/np.bincount(inv);return rows,np.interp(g,u,v,left=np.nan,right=np.nan)
old=[]
for p in sorted(base.glob('2026*/camera.csv')):
 rows,y=read(p);old.append(dict(name=p.parent.name,path=str(p.parent),kind='existing',curve=y))
assert len(old)==200
ref=np.nanmean([r['curve'] for r in old],axis=0);new=[];used={r['name'] for r in old}
for p in sorted(source.glob('sim_*/camera.csv')):
 rows,y=read(p);name=datetime.fromtimestamp(float(rows[0]['t_camera']),ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S');assert name not in used,'Timestamp name collision';used.add(name)
 new.append(dict(name=name,old_name=p.parent.name,path=str(p.parent),kind='new',curve=y))
assert len(new)==20
allrows=old+new
for r in allrows:
 y=r.pop('curve');m=np.isfinite(y)&np.isfinite(ref);den=np.sum((y[m]-y[m].mean())**2);r['r2']=float(1-np.sum((y[m]-ref[m])**2)/den) if m.sum()>=30 and den>1e-9 else None
ranked=sorted(allrows,key=lambda r:r['r2'] if r['r2'] is not None else -float('inf'),reverse=True);selected=ranked[:200];keep={r['name'] for r in selected};incoming=[r for r in new if r['name'] in keep];outgoing=[r for r in old if r['name'] not in keep];assert len(incoming)==len(outgoing)
stamp=datetime.now().strftime('%Y%m%d_%H%M%S');backup=base/'backup'/('new_recordings_replacement_'+stamp);report=R/'Report'/('Ferina40_New20_'+stamp);report.mkdir(parents=True);backup.mkdir()
for r in new:
 dst=base/r['name'] if r['name'] in keep else backup/r['name'];r['destination']=str(dst);assert not dst.exists()
for r in outgoing:r['destination']=str(backup/r['name']);assert not Path(r['destination']).exists()
manifest=dict(provenance='User confirmed new recordings; not independently verified from source images/video',reference='Fixed current 200-trial mean before replacement; same grid and scoring for all 220',timezone='Asia/Tokyo',new_trials=new,outgoing=outgoing,selected=selected)
(report/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
for r in outgoing+new:
 src=Path(r['path']).resolve();dst=Path(r['destination']).resolve();assert src.is_relative_to(R.resolve()) and dst.is_relative_to(base.resolve());src.rename(dst)
for r in new:
 folder=Path(r['destination']);rows,_=read(folder/'camera.csv');scale=float(rows[0]['mm_per_px'])
 (folder/'settings.json').write_text(json.dumps(dict(pixel_calibration=dict(mm_per_px=scale,source='CSV mm_per_px'),source_folder_name=r['old_name'],provenance='User-confirmed recording; original camera.csv unchanged'),indent=2),encoding='utf-8')
 (folder/'segment.json').write_text(json.dumps(dict(frames=len(rows),duration_s=float(rows[-1]['t_camera'])-float(rows[0]['t_camera']),relative_folder=r['name'],source_start_frame=int(rows[0]['frame']),source_end_frame=int(rows[-1]['frame']),note='Metadata reconstructed from supplied CSV; no source video or images provided'),indent=2),encoding='utf-8')
assert len(list(base.glob('2026*/camera.csv')))==200
summary=dict(new_total=20,new_selected=len(incoming),replaced=len(outgoing),new_not_selected=20-len(incoming),retained=200,minimum_r2=selected[-1]['r2'],mean_r2=float(np.mean([r['r2'] for r in selected])),report=str(report),backup=str(backup),name_map=[dict(old=r['old_name'],new=r['name'],selected=r['name'] in keep) for r in new]);(report/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
