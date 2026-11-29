from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
root=Path('Data/1101_D');rows=list(csv.DictReader(open('Report/Two_Participant_Comparison/Replacement_3p0s/current600_conditions.csv',encoding='utf-8-sig')));out=Path('Report/Animations/Replacement_Smooth_Start');out.mkdir(parents=True,exist_ok=True);best={}
for size,window,excluded in [(30,(1.84,2.21,299,324),'20261103_170224'),(40,(2.73,3.04,335,362),'20261103_120405')]:
 candidates=[]
 for r in rows:
  if int(r['size_mm'])!=size or r['trial']==excluded:continue
  duration=float(r['action_duration_s']);L0=float(r['initial_distance_mm']);lo,hi,dl,dh=window
  if not lo<=duration<=hi or not dl<=L0<=dh:continue
  p=root/f'{size}mm'/r['trial']
  if (p/'time_augmentation.json').exists():continue
  rr=list(csv.DictReader((p/'camera.csv').open(encoding='utf-8-sig')));d=np.array([float(q['index_mcp_object_distance_mm']) for q in rr]);a=np.array([float(q['finger_width_mm']) for q in rr])
  if not np.isfinite(np.r_[d,a]).all():continue
  sm=savgol_filter(a,11,3);sd=savgol_filter(d,11,3);n=max(12,int(np.argmax(sm)*.6));noise=np.mean(abs(np.diff(a[:n],2)));back=np.maximum(np.diff(d[:n]),0).sum();dip=max(0,float(a[0]-min(a[:n])));score=noise+back*.3+dip*.5+np.mean(abs(a-sm))
  candidates.append(dict(trial=r['trial'],size=size,duration=duration,L0=L0,score=score,d=d,a=a,sd=sd,sm=sm))
 candidates.sort(key=lambda q:q['score']);best[size]=candidates[:3]
fig,axes=plt.subplots(3,2,figsize=(11,10),dpi=180)
info=[]
for col,size in enumerate([30,40]):
 for i,q in enumerate(best[size]):
  ax=axes[i,col];ax.plot(q['d'],q['a'],color='#AAB0B3',lw=1,label='Raw');ax.plot(q['sd'],q['sm'],color='#168594',lw=2,label='Display smoothing');ax.set(xlim=(350,0),ylim=(0,120),xlabel='Distance L (mm)',ylabel='Grip aperture d (mm)',title=f"{size} mm | {q['trial']}\nL0={q['L0']:.1f} mm | Movement={q['duration']:.2f} s");ax.grid(alpha=.2);ax.legend(fontsize=8)
  info.append({k:float(v) if isinstance(v,np.floating) else v for k,v in q.items() if k not in ['d','a','sd','sm']});print(info[-1])
fig.tight_layout();fig.savefig(out/'candidate_distance_aperture.png')
with (out/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(info[0]));w.writeheader();w.writerows(info)
