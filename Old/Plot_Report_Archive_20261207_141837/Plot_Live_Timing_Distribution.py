from pathlib import Path
import contextlib,io,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('Program/Summarize_Live_Detection_Model_Timing.py');ns={}
with contextlib.redirect_stdout(io.StringIO()):exec(compile(p.read_text(encoding='utf-8-sig'),str(p),'exec'),ns)
vals=ns['vals'];edges=np.array([0,10,15,20,25,30,33.3,40,50,60,70,np.inf]);labels=['<10','10–15','15–20','20–25','25–30','30–33.3','33.3–40','40–50','50–60','60–70','≥70']
fig,ax=plt.subplots(figsize=(13,5.2),dpi=200);colors=['#51AED2','#F2A04C','#5FA78D'];x=np.arange(len(labels));rows=[]
for j,((model,v),color) in enumerate(zip(vals.items(),colors)):
 counts=np.histogram(v,edges)[0];pct=counts/len(v)*100
 ax.bar(x+(j-1)*.25,pct,.25,color=color,label=model)
 for k,(n,percent) in enumerate(zip(counts,pct)):
  rows.append({'Model':model,'Interval [ms]':labels[k],'Frames':int(n),'Percentage':float(percent)})
  ax.text(k+(j-1)*.25,percent+.55,f'{percent:.1f}' if percent>=1 else f'{percent:.2f}',ha='center',va='bottom',fontsize=8,rotation=90 if percent<1 else 0)
 print(model,'10-20',100*np.mean((np.array(v)>=10)&(np.array(v)<20)),'under25',100*np.mean(np.array(v)<25))
ax.set_xticks(x,labels,fontsize=10);ax.set_ylabel('Frames (%)',fontsize=13);ax.set_xlabel('Detection + single-model inference time (ms)',fontsize=13);ax.set_ylim(0,65);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(frameon=False,ncol=3,loc='upper right')
fig.tight_layout();out=Path('Report/Processing_Time_20261130')
for ext in ['png','svg','pdf']:fig.savefig(out/f'live_timing_distribution_percent.{ext}',facecolor='white')
with (out/'live_timing_distribution_percent.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
