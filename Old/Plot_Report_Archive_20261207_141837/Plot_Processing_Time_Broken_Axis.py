from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False})
d=16.739;v=np.array([.034,.176,.413]);y=np.arange(3)
fig,(a,b,c)=plt.subplots(1,3,sharey=True,figsize=(12,4.6),dpi=220,gridspec_kw={'width_ratios':[1,3.4,.7],'wspace':.09})
for ax in [a,b,c]:
 ax.barh(y,[d]*3,.44,color='#50B2E2');ax.barh(y,v,.44,left=d,color='#FFB264');ax.set_ylim(2.45,-.45);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.tick_params(length=0)
a.set_xlim(0,.5);a.set_xticks([0,.5]);a.set_yticks(y,['Function','MLP 5f','LSTM Full']);b.set_xlim(16.55,17.32);b.set_xticks([16.6,16.8,17,17.2]);b.tick_params(labelleft=False);b.spines['left'].set_visible(False)
c.set_xlim(33.1,33.5);c.set_xticks([33.3]);c.tick_params(labelleft=False);c.spines['left'].set_visible(False)
c.axvline(33.3,color='#444444',ls='--',lw=1.4)
c.text(33.3,-.64,'33.3 ms / frame (30 fps)',ha='right',va='bottom',fontsize=12,clip_on=False)
for yy,mm in zip(y,v):
 b.text(d+mm+.025,yy,f'{d+mm:.3f}',va='center',fontsize=12)
 b.annotate(f'{mm:.3f}',(d+mm/2,yy),xytext=(0,22),textcoords='offset points',ha='center',va='bottom',fontsize=12,color='#A95C18')
 b.text(16.63,yy,'16.739',ha='center',va='center',fontsize=11,color='#173F54')
# Diagonal marks indicate the omitted interval on both the axis and each bar.
for ax,edge in [(a,1),(b,0),(b,1),(c,0)]:
 for yy in [0,1]:
  ax.plot([edge-.013,edge+.013],[yy-.018,yy+.018],transform=ax.transAxes,color='#333333',clip_on=False,lw=1.2)
 for yy in (y if ax is a or (ax is b and edge==0) else []):
  ax.plot([edge-.013,edge+.013],[yy-.10,yy+.10],transform=ax.get_yaxis_transform(),color='white',clip_on=False,lw=5)
  ax.plot([edge-.013,edge+.013],[yy-.10,yy+.10],transform=ax.get_yaxis_transform(),color='#333333',clip_on=False,lw=1)
fig.legend(handles=[Patch(color='#50B2E2',label='Hand / object detection'),Patch(color='#FFB264',label='Model inference')],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.56,.005),fontsize=12)
fig.supxlabel('Processing time (ms)',y=.14,fontsize=15)
fig.subplots_adjust(left=.16,right=.97,top=.82,bottom=.29)
out=Path('Report/Processing_Time_20261130')
for ext in ['png','svg','pdf']:fig.savefig(out/f'detection_plus_single_model_broken_axis.{ext}',facecolor='white')
