import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('Data/1101_D');out=Path('Report/Dataset_Three_Examples_Highlighted');out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader(open('Report/Two_Participant_Comparison/Replacement_3p0s/current600_conditions.csv',encoding='utf-8-sig')));examples={20:('A','20261101_195719'),30:('B','20261103_143927'),40:('C','20261103_120147')};colors={20:'#EF737C',30:'#62ABD4',40:'#777777'};selected=[]
fig,ax=plt.subplots(figsize=(7.2,4.8),dpi=220)
for size,color in colors.items():
 rr=[r for r in rows if int(r['size_mm'])==size];ax.scatter([float(r['action_duration_s']) for r in rr],[float(r['initial_distance_mm']) for r in rr],s=11,c=color,alpha=.85,label=f'{size} mm (n={len(rr)})')
 label,name=examples[size];r=next(r for r in rr if r['trial']==name);x=float(r['action_duration_s']);y=float(r['initial_distance_mm']);ax.scatter(x,y,s=145,facecolors='none',edgecolors='#E38B26',linewidths=2,zorder=5);ax.annotate(label,(x,y),xytext=(10,12),textcoords='offset points',fontsize=13,fontweight='bold',color='#A95C0B',zorder=6);selected.append(dict(label=label,trial=name,size_mm=size,action_duration_s=x,initial_distance_mm=y))
ax.set_xlabel('Movement duration (s)',fontsize=16);ax.set_ylabel('Initial hand–object distance (mm)',fontsize=16);ax.tick_params(labelsize=12);ax.grid(alpha=.18);ax.set_axisbelow(True);ax.legend(fontsize=10,loc='lower right');fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(out/f'scatter_examples_ABC.{ext}')
plt.close(fig)
fig,ax=plt.subplots(figsize=(6.4,4.8),dpi=220)
for r in rows:
 size=int(r['size_mm']);p=root/f'{size}mm'/r['trial']/'camera.csv'
 rr=list(csv.DictReader(p.open(encoding='utf-8-sig')));d=np.array([float(q['index_mcp_object_distance_mm']) if q.get('index_mcp_object_distance_mm') else np.nan for q in rr]);a=np.array([float(q['finger_width_mm']) if q.get('finger_width_mm') else np.nan for q in rr]);x=d/d[0];special=r['trial']==examples[size][1]
 ax.plot(x,a,c=colors[size],alpha=.14 if not special else 1,lw=.5 if not special else 2.2,zorder=2 if special else 1)
 if special:
  label=examples[size][0];i=int(np.nanargmax(a));ax.annotate(label,(x[i],a[i]),xytext=(6,9 if size!=40 else -18),textcoords='offset points',fontsize=13,fontweight='bold',color=colors[size],zorder=6)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0],color=c,label=f'{size} mm') for size,c in colors.items()],fontsize=11,loc='lower left');ax.set_xlabel('Normalized distance l = L/L₀',fontsize=16);ax.set_ylabel('Grip aperture d (mm)',fontsize=16);ax.tick_params(labelsize=12);ax.grid(alpha=.18);fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(out/f'd_l_examples_ABC.{ext}')
with (out/'examples.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
print(out)
