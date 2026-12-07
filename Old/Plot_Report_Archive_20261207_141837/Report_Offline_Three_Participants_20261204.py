from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd();out=R/'Report/Offline_Three_Participants_20261204';out.mkdir(parents=True,exist_ok=True)
paths=[R/'Data/1101_D_PreAction15/Result/Joint_Three_Models_LinearFit5_CurrentV_CV5_20261123_153838',R/'Data/1115_Song/Result/Joint_Three_Models_LinearFit5_CurrentV_CV5_20261123_153753',R/'Data/1118_ferina/Result/Ferina_Three_Models_LinearFit5_CurrentV_CV5_20261202_195842_233260'];models=['Function','MLP 5f','LSTM Full'];metrics=['mae_mm','rmse_mm','r2'];lookup={};sources=[]
for i,p in enumerate(paths,1):
 with (p/'oof_per_trial_metrics.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 assert len(rows)==1800
 for model in models:
  subset=[r for r in rows if r['model']==model];assert len({(r['size_cm'],r['trial']) for r in subset})==600
  assert set(int(r['fold']) for r in subset)==set(range(1,6))
  for metric in metrics:
   values=np.array([float(r[metric]) for r in subset]);assert np.isfinite(values).all();lookup[(i,model,metric)]=(float(values.mean()),float(values.std(ddof=1)))
 sources.append(dict(participant=i,results=str(p),oof_sha256=hashlib.sha256((p/'oof_per_trial_metrics.csv').read_bytes()).hexdigest()))
summary=[];cell=[]
for model in models:
 line=[{'Function':'Function Approximation','MLP 5f':'MLP (5 Frame)','LSTM Full':'LSTM (Full)'}[model]]
 for metric in metrics:
  values=[lookup[(i,model,metric)][0] for i in (1,2,3)];mean=float(np.mean(values));sd=float(np.std(values,ddof=1));summary.append(dict(model=model,metric=metric,participant_mean=mean,sd_across_participants=sd,n_participants=3));digits=3 if metric=='r2' else 2;line.append(f'{mean:.{digits}f} ± {sd:.{digits}f}')
 cell.append(line)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig=plt.figure(figsize=(14,9),facecolor='white');fig.text(.05,.955,'Offline Prediction Performance',fontsize=25,fontweight='bold');fig.text(.05,.918,'5-fold cross-validation | 3 participants × 600 trials | Separate participant models',fontsize=11,color='0.4')
ta=fig.add_axes([.05,.63,.90,.25]);ta.axis('off');table=ta.table(cellText=cell,colLabels=['Model','MAE [mm]','RMSE [mm]',r'R$^2$'],cellLoc='center',colWidths=[.34,.22,.22,.22],bbox=[0,0,1,1]);table.auto_set_font_size(False);table.set_fontsize(13)
for (r,c),cl in table.get_celld().items():
 cl.set_edgecolor('#b6c6d5');cl.set_linewidth(.7)
 if r==0:cl.set_facecolor('#102d46');cl.set_text_props(color='white',weight='bold')
 else:cl.set_facecolor('white' if r%2 else '#f2f6fa')
 if c==0 and r>0:cl.set_text_props(ha='left')
fig.text(.05,.603,'Table: mean ± sample SD across the three participant means (n=3).',fontsize=10,color='0.35')
colors=['#51b3df','#ffa95a','#63a577'];axes=[fig.add_axes([.07+j*.31,.13,.265,.37]) for j in range(3)]
for ax,metric,title in zip(axes,metrics,['MAE (mm)','RMSE (mm)',r'R$^2$']):
 x=np.arange(3);w=.24
 for i,color in zip((1,2,3),colors):
  means=[lookup[(i,m,metric)][0] for m in models];sd=[lookup[(i,m,metric)][1] for m in models];pos=x+(i-2)*w;ax.bar(pos,means,width=w,color=color,label=f'Participant {i}',yerr=sd,capsize=3,error_kw=dict(lw=1,color='0.4'))
  for xx,mean,err in zip(pos,means,sd):ax.text(xx,mean+err+(.02 if metric=='r2' else .15),f'{mean:.3f}' if metric=='r2' else f'{mean:.2f}',ha='center',fontsize=8)
 ax.set_xticks(x,models);ax.set_title(title,fontsize=14);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
 if metric=='r2':ax.set_ylim(0,1.16)
 else:ax.set_ylim(0,max(lookup[(i,m,metric)][0]+lookup[(i,m,metric)][1] for i in (1,2,3) for m in models)*1.20)
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.565),ncol=3,frameon=False);fig.text(.05,.065,'Bars: participant trial means; error bars: SD across 600 out-of-fold trial scores within each participant.',fontsize=10,color='0.35');fig.text(.05,.035,'LinearFit5 | MLP: 128-sample MC Dropout median | LSTM: standard inference | No real-time trials included.',fontsize=10,color='0.35')
for ext in ('png','svg'):fig.savefig(out/f'offline_prediction_performance.{ext}',dpi=200)
(out/'results_and_sources.json').write_text(json.dumps(dict(overall=summary,participants=[dict(participant=i,model=m,metric=k,mean=lookup[(i,m,k)][0],trial_sd=lookup[(i,m,k)][1]) for i in (1,2,3) for m in models for k in metrics],sources=sources,table_sd_definition='Sample standard deviation of three participant means; not pooled trial SD',bar_error_definition='Sample SD across 600 trial scores per participant',mlp_inference='128-sample MC Dropout median'),indent=2),encoding='utf-8');print(json.dumps(cell));print(out)
