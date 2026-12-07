from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd();root=R/'Data/Ferina_Realtime/three_model_live_20261203_143434_370846';out=R/'Report/Ferina_Realtime_Crop_20261203';out.mkdir(parents=True,exist_ok=True);plans=[]
def median(a):return np.array([np.nanmedian(a[max(0,i-2):i+3]) if np.isfinite(a[max(0,i-2):i+3]).any() else np.nan for i in range(len(a))])
for folder in sorted(p for p in root.glob('trial_*') if p.is_dir()):
 with (folder/'predictions.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 t=np.array([float(r['t_camera']) for r in rows]);t-=t[0];d=np.array([float(r['index_mcp_object_distance_mm']) for r in rows]);a=np.array([float(r['finger_width_mm']) for r in rows]);valid=np.array([r['valid']=='True' for r in rows]);d[~valid]=np.nan;a[~valid]=np.nan;ds=median(d);aa=median(a);n=len(rows);lo=0;hi=n-1;flags=[]
 if valid.mean()<.9:flags.append('low_detection_coverage')
 initial=np.nanmedian(ds[:min(5,n)]);onset=None
 for i in range(1,n-2):
  if np.all(np.isfinite(ds[i:i+3])) and np.all(ds[i:i+3]<initial-8):onset=i;break
 if onset is None:flags.append('no_clear_approach')
 else:
  near=np.flatnonzero((np.arange(n)>onset)&(ds<90))
  if not len(near):flags.append('no_near_object_phase')
  else:
   peak=int(onset+np.nanargmax(aa[onset:near[0]+1]));closure=None
   for i in range(max(peak+1,int(near[0])),n-5):
    if np.all(np.isfinite(aa[i:i+6])) and np.ptp(aa[i:i+6])<4 and np.nanmedian(ds[i:i+6])<90 and aa[i]<aa[peak]-8:closure=i;break
   if closure is None:flags.append('no_stable_closure')
   else:
    # First stable closing platform is the boundary anchor; use a robust median baseline.
    abase=float(np.nanmedian(aa[closure:closure+6]));dbase=float(np.nanmedian(ds[closure:closure+6]));departure=None
    for i in range(closure+6,n-2):
     if np.all(aa[i:i+3]>abase+6) or np.all(ds[i:i+3]>dbase+12):departure=i;break
    hi=min(n-1,closure+10)
    if departure is not None:hi=min(hi,departure-1)
    # Require sufficient pre-action valid frames; retain 10 samples before detected approach.
    candidate=max(0,onset-10)
    if valid[candidate:onset].sum()>=5:lo=candidate
 if flags:lo=0;hi=n-1
 plans.append(dict(trial=folder.name,lo=lo,hi=hi,old_frames=n,new_frames=hi-lo+1,start_s=float(t[lo]),end_s=float(t[hi]),flags=flags))
for page in range((len(plans)+11)//12):
 fig,axes=plt.subplots(4,3,figsize=(16,12))
 for ax,plan in zip(axes.flat,plans[page*12:page*12+12]):
  with (root/plan['trial']/'predictions.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
  t=np.array([float(x['elapsed_s']) for x in r]);a=np.array([float(x['finger_width_mm']) for x in r]);d=np.array([float(x['index_mcp_object_distance_mm']) for x in r]);ax.plot(t,a,color='#e64b35',label='Aperture');ax.plot(t,d/4,color='#287db5',label='Distance / 4');ax.axvspan(plan['start_s'],plan['end_s'],color='green',alpha=.1);ax.axvline(plan['start_s'],color='green');ax.axvline(plan['end_s'],color='green');ax.set_title(plan['trial'][15:]+(' REVIEW' if plan['flags'] else ''),fontsize=10);ax.grid(alpha=.2)
 for ax in axes.flat[len(plans[page*12:page*12+12]):]:ax.set_visible(False)
 fig.tight_layout();fig.savefig(out/f'boundaries_{page+1}.png',dpi=110);plt.close(fig)
(out/'plan.json').write_text(json.dumps(plans,indent=2),encoding='utf-8');print('Total',len(plans),'auto crop',sum(p['new_frames']<p['old_frames'] for p in plans),'review',sum(bool(p['flags']) for p in plans))
