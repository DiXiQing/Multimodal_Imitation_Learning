import csv,json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter,find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('Data/1101_D/40mm');out=Path('Report/Animations/Replacement40_AtLeast330');out.mkdir(parents=True,exist_ok=True);candidates=[]
for p in sorted(root.glob('20*/camera.csv')):
 if (p.parent/'time_augmentation.json').exists():continue
 rows=list(csv.DictReader(p.open(encoding='utf-8-sig')))
 try:
  t=np.array([float(r['t_camera']) for r in rows]);t-=t[0];d=np.array([float(r['index_mcp_object_distance_mm']) for r in rows]);a=np.array([float(r['finger_width_mm']) for r in rows])
 except (ValueError,KeyError):continue
 if not 2.7<=t[-1]<=3.0 or not np.isfinite(np.r_[d,a]).all() or not (np.diff(t)>0).all():continue
 sm=savgol_filter(a,9,3);sd=savgol_filter(d,9,3);peak=np.argmax(sm);amp=sm.max()-min(sm[0],sm[-1]);noise=np.sqrt(np.mean((a-sm)**2));bumps=len(find_peaks(sm,prominence=amp*.15)[0]);back=np.maximum(np.diff(sd),0).sum()/max(d[0]-d[-1],1);rough=np.mean(abs(np.diff(sm,2)));score=noise+rough+back*20+max(0,bumps-1)*10+abs(t[-1]-2.95)*2
 if peak<5 or peak>len(a)-8:score+=10
 candidates.append(dict(trial=p.parent.name,duration_s=float(t[-1]),initial_distance_mm=float(d[0]),peak_mm=float(max(a)),noise_mm=float(noise),score=float(score),t=t,d=d,a=a,sm=sm))
candidates.sort(key=lambda r:r['score']);candidates=[r for r in candidates if r['initial_distance_mm']>=330];top=candidates[:3];print('eligible',len(candidates))
fig,axes=plt.subplots(len(top),2,figsize=(11,max(3,len(top)*2.3)),squeeze=False)
for i,r in enumerate(top):
 print({k:round(v,3) if isinstance(v,float) else v for k,v in r.items() if k not in ['t','d','a','sm']})
 axes[i,0].plot(r['t'],r['a'],color='#888888',lw=1,label='Raw');axes[i,0].plot(r['t'],r['sm'],color='#168594',lw=1.8,label='Display smoothing');axes[i,0].set(title=f"{r['trial']} | {r['duration_s']:.2f} s",xlabel='Time (s)',ylabel='Grip aperture (mm)');axes[i,0].legend(fontsize=8)
 axes[i,1].plot(r['d'],r['a'],color='#168594');axes[i,1].invert_xaxis();axes[i,1].set(xlabel='Distance L (mm)',ylabel='Grip aperture d (mm)')
 for ax in axes[i]:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'candidate_comparison.png',dpi=140)
fields=['trial','duration_s','initial_distance_mm','peak_mm','noise_mm','score']
with (out/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(candidates)
