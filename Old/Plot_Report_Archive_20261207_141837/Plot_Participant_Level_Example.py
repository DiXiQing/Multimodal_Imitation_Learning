import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=json.loads(Path('outputs/realtime_cube_size_20261129/results.json').read_text())['rows']
models=['Function','MLP 5f','LSTM Full'];people=['Participant 1 (D1)','Participant 2 (Song)']
values=np.array([[sum(r[3]*r[6] for r in rows if r[0]==p and r[2]==m)/sum(r[3] for r in rows if r[0]==p and r[2]==m) for m in models] for p in people])
means=values.mean(axis=0);sds=values.std(axis=0,ddof=1);x=np.arange(3)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(8.8,5.7),dpi=200)
ax.bar(x,means,width=.56,color='#C8E3DF',edgecolor='#79ABA5',label='Mean across participants',zorder=2)
ax.errorbar(x,means,yerr=sds,fmt='none',ecolor='#34495A',elinewidth=1.5,capsize=6,zorder=3,label='SD across participants')
for i,color in enumerate(['#259BCB','#EF943F']):
 ax.plot(x,values[i],'-o',color=color,lw=1.4,markersize=7,label=f'Participant {i+1}',zorder=4)
 for xx,yy in zip(x,values[i]):ax.annotate(f'{yy:.2f}',(xx,yy),xytext=(10,0 if i==0 else -9),textcoords='offset points',color=color,fontsize=11)
for xx,yy in zip(x,means):ax.text(xx-.33,yy+.12,f'Mean {yy:.2f}',fontsize=10,color='#34495A',ha='center')
ax.set_xticks(x,['Function','MLP 5f','LSTM Full']);ax.set_ylabel('RMSE (mm)');ax.set_ylim(0,11);ax.set_xlim(-.6,2.65);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
ax.set_title('Real-Time Performance: Participant-Level Summary',fontsize=16,pad=18)
ax.legend(loc='upper right',fontsize=10,frameon=False)
fig.text(.5,.045,'n = 2 participants | Bar height: mean of participant means | Error bars: sample SD across participants',ha='center',fontsize=9)
fig.text(.5,.015,'Layout example using RMSE; normalized errors should be shown alongside it after source verification.',ha='center',fontsize=9,color='#666666')
fig.tight_layout(rect=(0,.08,1,1))
out=Path('Report/Realtime_NRMSE_20261129')
for ext in ['png','svg','pdf']:fig.savefig(out/f'participant_level_bar_points_example.{ext}',facecolor='white')
print('means',means,'SD',sds)

