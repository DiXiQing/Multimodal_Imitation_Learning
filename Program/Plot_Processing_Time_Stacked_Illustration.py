from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
names=['Function','MLP 5f','LSTM Full'];detection=16.739;model=np.array([.034,.176,.413]);total=detection+model;y=np.arange(3)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(11,4.3),dpi=220)
ax.barh(y,[detection]*3,height=.48,color='#50B2E2',label='Hand / object detection')
ax.barh(y,model,left=detection,height=.48,color='#FFB264',label='Model inference')
for yy,mm,tt in zip(y,model,total):
 ax.text(8.3,yy,'16.739',ha='center',va='center',fontsize=12,color='#173F54')
 ax.annotate(f'{mm:.3f}',(detection+mm/2,yy),xytext=(-25,-27),textcoords='offset points',ha='center',fontsize=11,color='#A95C18',arrowprops=dict(arrowstyle='-',color='#A95C18',lw=.8))
 ax.text(tt+.18,yy,f'{tt:.3f}',ha='left',va='center',fontsize=12)
ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,19);ax.set_xticks(np.arange(0,19,2));ax.set_xlabel('Processing time (ms)',fontsize=15);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.tick_params(length=0)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.23),ncol=2,frameon=False,fontsize=12)
fig.subplots_adjust(left=.16,right=.97,top=.78,bottom=.17)
out=Path('Report/Processing_Time_20261130');out.mkdir(exist_ok=True)
for ext in ['png','svg','pdf']:fig.savefig(out/f'detection_plus_single_model_illustration.{ext}',facecolor='white')
