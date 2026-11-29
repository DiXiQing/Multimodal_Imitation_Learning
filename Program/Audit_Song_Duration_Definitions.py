import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('Data/1115_Song');out=Path('Report/Song_Duration_Definition_Audit');out.mkdir(parents=True,exist_ok=True);data=[]
for size in [20,30,40]:
 for p in sorted((root/str(size)).glob('20*/camera.csv')):
  rows=list(csv.DictReader(p.open(encoding='utf-8-sig')));meta=json.loads((p.parent/'segment.json').read_text(encoding='utf-8-sig'));times={int(r['frame']):float(r['t_camera']) for r in rows};total=float(rows[-1]['t_camera'])-float(rows[0]['t_camera']);onset=meta.get('onset_row',meta.get('onset'));closure=meta.get('closure_confirmed_row',meta.get('stable'));action=times[closure]-times[onset] if onset in times and closure in times else np.nan
  data.append(dict(size_mm=size,trial=p.parent.name,clip_duration_s=total,movement_duration_s=action,initial_distance_mm=float(rows[0]['index_mcp_object_distance_mm']),time_modified=(p.parent/'time_augmentation.json').exists()))
fig,axes=plt.subplots(1,2,figsize=(13,5),dpi=160)
for ax,key,title in zip(axes,['clip_duration_s','movement_duration_s'],['Full retained clip (first to last frame)','Movement only (onset to closure confirmation)']):
 for size,c in [(20,'#EF737C'),(30,'#62ABD4'),(40,'#777777')]:
  rr=[r for r in data if r['size_mm']==size and np.isfinite(r[key])];ax.scatter([r[key] for r in rr],[r['initial_distance_mm'] for r in rr],s=12,c=c,alpha=.8,label=f'{size} mm (n={len(rr)})')
 ax.axvline(3,c='#d08030',ls='--',lw=1);ax.set(title=title,xlabel='Duration (s)',ylabel='Initial hand–object distance (mm)');ax.grid(alpha=.2);ax.legend(fontsize=9)
fig.tight_layout();fig.savefig(out/'two_duration_distributions.png')
with (out/'current600_duration_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
for size in [20,30,40]:
 rr=[r for r in data if r['size_mm']==size];print(size,'n',len(rr),'distance',min(r['initial_distance_mm'] for r in rr),max(r['initial_distance_mm'] for r in rr),'modified',sum(r['time_modified'] for r in rr))
 for key in ['clip_duration_s','movement_duration_s']:
  a=np.array([r[key] for r in rr]);a=a[np.isfinite(a)];print(key,'n',len(a),'range',a.min(),a.max(),'le3',sum(a<=3),'gt3',sum(a>3),'gt3.5',sum(a>3.5))
