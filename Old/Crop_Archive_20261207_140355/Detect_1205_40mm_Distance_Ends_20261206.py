from pathlib import Path
import csv,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path('Data/1205_Collected/4');out=Path('Report/1205_40mm_Distance_End_20261206');out.mkdir(parents=True,exist_ok=True);plan={};audit=[];curves=[]
for folder in sorted(base.iterdir()):
 if not folder.is_dir() or not folder.name.startswith('2026') or not (folder/'camera.csv').exists():continue
 rows=list(csv.DictReader((folder/'camera.csv').open(encoding='utf-8-sig')));d=np.array([float(r['index_mcp_object_distance_mm']) if r.get('index_mcp_object_distance_mm') else np.nan for r in rows]);t=np.array([float(r['t_camera'])-float(rows[0]['t_camera']) for r in rows]);end=None
 # Five-frame median is used ONLY to locate the boundary; stored samples are unchanged.
 smooth=np.array([np.median(d[max(0,i-2):i+3]) if np.isfinite(d[max(0,i-2):i+3]).all() else np.nan for i in range(len(d))])
 if len(d)>=15 and np.isfinite(d[0]):
  stable=None
  for i in range(5,len(d)-7):
   window=smooth[i:i+5]
   if np.isfinite(window).all() and np.max(window)<70 and np.ptp(window)<=3 and d[0]-np.median(window)>40:
    stable=i;break
  if stable is not None:
   low=stable
   for j in range(stable+5,len(d)-2):
    if not np.isfinite(smooth[low:j+3]).all():break
    low=stable+int(np.argmin(smooth[stable:j+1]))
    if np.all(smooth[j:j+3]>smooth[low]+3) and t[j+2]-t[j]<.2:
     # Backtrack to the first sustained departure >1 mm above the local minimum.
     onset=next((k for k in range(low+1,j+1) if np.all(smooth[k:j+3]>smooth[low]+1)),j)
     candidate=max(low,onset-1)
     if len(d)-candidate-1>=2:end=candidate
     break
 if end is not None:
  plan[folder.name]=[0,float(t[end])+1e-6];curves.append((folder.name,t,d,end));audit.append(dict(trial=folder.name,old_frames=len(d),new_frames=end+1,removed=len(d)-end-1,end_s=float(t[end]),distance_end_mm=float(d[end])))
(out/'plan.json').write_text(json.dumps(plan,indent=2));(out/'audit.json').write_text(json.dumps(audit,indent=2))
fig,axs=plt.subplots(max(1,(len(curves)+3)//4),4,figsize=(16,max(1,(len(curves)+3)//4)*3))
for ax,item in zip(axs.flat,curves):
 name,t,d,end=item;ax.plot(t,d,color='0.75');ax.plot(t[:end+1],d[:end+1],color='#287db5');ax.axvline(t[end],color='red',ls='--');ax.set_title(name,fontsize=9);ax.grid(alpha=.2)
for ax in axs.flat[len(curves):]:ax.axis('off')
fig.tight_layout();fig.savefig(out/'boundary_preview.png',dpi=130);plt.close(fig)
print('Current direct trials',sum(1 for f in base.iterdir() if (f/'camera.csv').exists()),'Proposed trims',len(plan),'Removed frames',sum(r['removed'] for r in audit))
