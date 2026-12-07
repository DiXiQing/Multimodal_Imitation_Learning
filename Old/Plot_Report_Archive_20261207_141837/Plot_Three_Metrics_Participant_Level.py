import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=json.loads(Path('outputs/realtime_cube_size_20261129/results.json').read_text())['rows']
norm=json.loads(Path('Report/Realtime_NRMSE_20261129/results.json').read_text())['results']
models=['Function','MLP 5f','LSTM Full'];people=['Participant 1 (D1)','Participant 2 (Song)']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(14,4.8),dpi=240)
for ax,idx,label in zip(axs,[6,None,8],['RMSE (mm)','NRMSE (%)','R²']):
 if idx is None:
  vals=np.array([[next(r['nrmse_mean_pct'] for r in norm if r['participant']==p and r['model']==m) for m in models] for p in people])
 else:
  vals=np.array([[sum(r[3]*r[idx] for r in rows if r[0]==p and r[2]==m)/sum(r[3] for r in rows if r[0]==p and r[2]==m) for m in models] for p in people])
 means=vals.mean(0);sd=vals.std(0,ddof=1);x=np.arange(3)
 ax.bar(x,means,.57,color='#C8E3DF',edgecolor='#79ABA5',lw=1,label='Participant mean',zorder=2)
 ax.errorbar(x,means,yerr=sd,fmt='none',ecolor='#34495A',elinewidth=1.4,capsize=5,zorder=3)
 for i,color in enumerate(['#259BCB','#EF943F']):
  ax.plot(x,vals[i],'-o',color=color,lw=1.3,markersize=6,label=f'Participant {i+1}',zorder=4)
  for xx,yy in zip(x,vals[i]):
   ax.annotate(f'{yy:.3f}' if idx==8 else f'{yy:.2f}',(xx,yy),xytext=(16,10 if i==0 else -17),textcoords='offset points',ha='center',fontsize=10,color=color)
 for xx,yy in zip(x,means):
  ax.annotate(f'{yy:.3f}' if idx==8 else f'{yy:.2f}',(xx,1.3 if idx!=8 else .55),xytext=(0,0),textcoords='offset points',ha='center',va='center',fontsize=11,fontweight='bold',color='#244B48',zorder=6)
 ax.set_xticks(x,models,fontsize=12);ax.set_ylabel(label,fontsize=15);ax.set_xlim(-.5,2.5);ax.set_ylim(0,1.08 if idx==8 else 12);ax.grid(axis='y',color='#E4E8ED');ax.set_axisbelow(True);ax.tick_params(length=0,labelsize=12)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=12,bbox_to_anchor=(.5,1.0))
fig.subplots_adjust(left=.055,right=.99,bottom=.12,top=.85,wspace=.30)
out=Path('Report/Realtime_NRMSE_20261129')
for ext in ['png','svg','pdf']:fig.savefig(out/f'three_metrics_participant_level_preview.{ext}',facecolor='white')

