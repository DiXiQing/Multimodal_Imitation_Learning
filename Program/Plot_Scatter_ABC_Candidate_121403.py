import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('Data/1101_D');out=Path('Report/Dataset_Selected_ABC_20261129/Candidate_121403');out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader(open('Report/Two_Participant_Comparison/Replacement_3p0s/current600_conditions.csv',encoding='utf-8-sig')));examples={20:('A','20261101_195546'),30:('B','20261103_144238'),40:('C','20261103_121403')};colors={20:'#EF737C',30:'#62ABD4',40:'#777777'};selected=[]
fig,ax=plt.subplots(figsize=(8,5.7),dpi=220)
for size,color in colors.items():
 rr=[r for r in rows if int(r['size_mm'])==size];ax.scatter([float(r['action_duration_s']) for r in rr],[float(r['initial_distance_mm']) for r in rr],s=11,c=color,alpha=.85,label=f'{size} mm (n={len(rr)})')
 label,name=examples[size];r=next(r for r in rr if r['trial']==name);x=float(r['action_duration_s']);y=float(r['initial_distance_mm']);ax.scatter(x,y,s=145,facecolors='none',edgecolors='#E38B26',linewidths=2,zorder=5);ax.annotate(label,(x,y),xytext=(10,12),textcoords='offset points',fontsize=13,fontweight='bold',color='#A95C0B',zorder=6);selected.append(dict(label=label,trial=name,size_mm=size,action_duration_s=x,initial_distance_mm=y))
ax.set_xlabel('Trial duration (s)',fontsize=16);ax.set_ylabel('Initial hand–object distance (mm)',fontsize=16);ax.tick_params(labelsize=14);ax.grid(alpha=.18);ax.set_axisbelow(True);ax.legend(fontsize=14,loc='lower right');fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(out/f'scatter_examples_ABC.{ext}')
plt.close(fig)

with (out/'examples.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
print(out)


