import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('outputs/realtime_cube_size_20261129');data=json.loads((root/'results.json').read_text())['rows'];norm=json.loads(Path('Report/Realtime_NRMSE_20261129/results.json').read_text())['results']
# Pool equal-size trial groups, retaining the within-group and between-group variance.
def stats(part,model,idx):
 rr=[r for r in data if r[0]==part and r[2]==model];n=sum(r[3] for r in rr);mean=sum(r[3]*r[idx] for r in rr)/n;sd=(sum((r[3]-1)*r[idx+1]**2+r[3]*(r[idx]-mean)**2 for r in rr)/(n-1))**.5;return mean,sd
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,4,figsize=(15,4.7),dpi=220)
models=['Function','MLP 5f','LSTM Full'];people=['Participant 1 (D1)','Participant 2 (Song)'];colors=['#50B2E2','#FFB264'];handles=[]
for ax,idx,title in zip(axs,[4,6,None,8],['MAE (mm)','RMSE (mm)','NRMSE (%) *','R²']):
 for p,(person,color) in enumerate(zip(people,colors)):
  if idx is None:
   rows=[next(r for r in norm if r['participant']==person and r['model']==m) for m in models];means=[r['nrmse_mean_pct'] for r in rows];sds=[r['nrmse_sd_pct'] for r in rows]
  else:
   ss=[stats(person,m,idx) for m in models];means=[r[0] for r in ss];sds=[r[1] for r in ss]
  xx=np.arange(3)+(p-.5)*.36;bars=ax.bar(xx,means,.36,color=color,yerr=sds,error_kw=dict(ecolor='#555555',elinewidth=1.15,capsize=3),label=f'Participant {p+1}')
  for x,y,e in zip(xx,means,sds):ax.text(x,y+e+(0.018 if idx==8 else .18),f'{y:.3f}' if idx==8 else f'{y:.2f}',ha='center',va='bottom',fontsize=9)
  if ax is axs[0]:handles.append(bars)
 ax.set_title(title,fontsize=14,pad=13);ax.set_xticks(range(3),['Function','MLP 5f','LSTM Full'],fontsize=10);ax.grid(axis='y',color='#E4E8ED');ax.set_axisbelow(True);ax.tick_params(length=0);ax.set_ylim(0,1.2 if idx==8 else 16 if idx==6 else 13)
fig.legend(handles,['Participant 1','Participant 2'],loc='upper center',ncol=2,frameon=False,fontsize=12,bbox_to_anchor=(.5,1.0))
fig.subplots_adjust(left=.04,right=.99,bottom=.19,top=.80,wspace=.30)
fig.text(.5,.035,'* Preliminary NRMSE: participant-specific measured aperture range; Participant 1 source consistency check pending.',ha='center',fontsize=10,color='#555555')
out=Path('Report/Realtime_NRMSE_20261129')
for ext in ['png','svg','pdf']:fig.savefig(out/f'realtime_four_metrics_one_row_preview.{ext}',facecolor='white')
