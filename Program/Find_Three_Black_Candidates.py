import csv
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path('Data/1101_D');out=Path('Report/Dataset_Selected_ABC_20261129/Three_Black_Candidates');out.mkdir(exist_ok=True)
rows=list(csv.DictReader(open('Report/Two_Participant_Comparison/Replacement_3p0s/current600_conditions.csv',encoding='utf-8-sig')))
def load(size,name):
 rr=list(csv.DictReader((base/f'{size}mm'/name/'camera.csv').open(encoding='utf-8-sig')));t=np.array([float(r['t_camera']) for r in rr]);t-=t[0]
 L=np.array([float(r['index_mcp_object_distance_mm']) for r in rr]);a=np.array([float(r['finger_width_mm']) for r in rr]);L0=L[0];tt=np.linspace(0,t[-1],500)
 def sm(v):
  f=savgol_filter(v,11,3);f+=np.interp(t,t[[0,-1]],(v-f)[[0,-1]]);return np.maximum(0,PchipInterpolator(t,f)(tt))
 return sm(L)/L0,sm(a)
def cross(x,a,levels):
 i=np.argmax(a);return np.interp(levels,np.maximum.accumulate(a[:i+1]),x[:i+1])
bx,ba=load(30,'20261103_144238');bc=cross(bx,ba,[40,60,80,90]);ax0,aa=load(20,'20261101_195546')
cs=[]
for r in rows:
 if int(r['size_mm'])!=40 or float(r['action_duration_s'])<2:continue
 x,a=load(40,r['trial']);peak=max(a)
 if not 97<peak<108:continue
 c=cross(x,a,[40,60,80,90]);margin=c-bc
 # Prefer a right-shifted opening limb and a roughly 100 mm peak.
 score=np.mean((c-np.array([.99,.965,.90,.80]))**2)*100+abs(peak-100)*.015+max(0,-min(margin))*5
 cs.append((score,r,x,a))
chosen=[]
for lo,hi in [(330,380),(295,330),(240,295)]:
 pool=[c for c in cs if lo<=float(c[1]['initial_distance_mm'])<hi]
 chosen.append(min(pool,key=lambda c:c[0]))
fig,axs=plt.subplots(1,3,figsize=(16.5,5),dpi=180)
summary=[]
for k,((score,r,x,a),ax) in enumerate(zip(chosen,axs),1):
 ax.plot(ax0,aa,color='#E94F64',lw=2,label='A: 20 mm');ax.plot(bx,ba,color='#228FCC',lw=2,label='B: 30 mm');ax.plot(x,a,color='#333333',lw=2.6,label=f'C{k}: 40 mm')
 ax.set(xlim=(.05,1.05),ylim=(0,120),xlabel=r'Normalized distance $L/L_0$');ax.grid(alpha=.18);ax.set_title(f"C{k}: {r['trial']}\nInitial distance {float(r['initial_distance_mm']):.1f} mm | {float(r['action_duration_s']):.2f} s",fontsize=11);ax.legend(fontsize=9,loc='lower left')
 summary.append(dict(candidate=f'C{k}',trial=r['trial'],initial_distance_mm=r['initial_distance_mm'],trial_duration_s=r['action_duration_s'],smoothed_peak_mm=float(max(a))))
axs[0].set_ylabel('Grip aperture d (mm)');fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(out/f'three_black_candidates.{ext}')
with (out/'candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
print(summary)

