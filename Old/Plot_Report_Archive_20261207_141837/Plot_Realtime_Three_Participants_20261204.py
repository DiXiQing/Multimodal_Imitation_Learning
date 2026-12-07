from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd();out=R/'Report/Realtime_Three_Participants_20261204';out.mkdir(parents=True,exist_ok=True);models=['Function','MLP 5f','LSTM Full'];keys=['predicted_function_mm','predicted_mlp_mm','predicted_lstm_mm'];old=json.loads((R/'outputs/realtime_cube_size_20261129/results.json').read_text())['rows'];norm=json.loads((R/'Report/Realtime_NRMSE_20261129/results.json').read_text())['results'];people=['Participant 1 (D1)','Participant 2 (Song)'];values={};raw=[];truth=[]
for metric,index in [('rmse',6),('r2',8)]:values[metric]=[[sum(r[3]*r[index] for r in old if r[0]==p and r[2]==m)/sum(r[3] for r in old if r[0]==p and r[2]==m) for m in models] for p in people]
values['nrmse']=[[next(r['nrmse_mean_pct'] for r in norm if r['participant']==p and r['model']==m) for m in models] for p in people]
counts={}
for size in (2,3,4):
 files=sorted((R/f'Data/1118_ferina/RealTime/{size}').glob('trial_*/predictions.csv'));counts[size*10]=len(files)
 for p in files:
  with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  def finite(v):
   try:return bool(np.isfinite(float(v)))
   except (ValueError,TypeError):return False
  common=[r for r in rows if r['valid'].lower() in ('true','1') and r['common_valid'].lower() in ('true','1') and all(finite(r[k]) for k in ['finger_width_mm',*keys])];y=np.array([float(r['finger_width_mm']) for r in common]);assert len(y)>1;truth.extend(y);den=np.sum((y-y.mean())**2);assert den>0
  for model,key in zip(models,keys):
   e=np.array([float(r[key]) for r in common])-y;raw.append(dict(trial=p.parent.name,model=model,rmse=float(np.sqrt(np.mean(e**2))),r2=float(1-np.sum(e**2)/den)))
assert counts=={20:27,30:27,40:27},counts
span=float(max(truth)-min(truth));values['rmse'].append([float(np.mean([r['rmse'] for r in raw if r['model']==m])) for m in models]);values['r2'].append([float(np.mean([r['r2'] for r in raw if r['model']==m])) for m in models]);values['nrmse'].append([100*v/span for v in values['rmse'][2]])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False});fig,axs=plt.subplots(1,3,figsize=(15,5));summary={}
for ax,metric,label in zip(axs,['rmse','nrmse','r2'],['RMSE (mm)','NRMSE (%)',r'R$^2$']):
 vals=np.array(values[metric]);mean=vals.mean(0);sd=vals.std(0,ddof=1);summary[metric]=dict(participant_values=vals.tolist(),mean=mean.tolist(),sd_across_participants=sd.tolist());x=np.arange(3)
 ax.bar(x,mean,.57,color='#C8E3DF',edgecolor='#79ABA5',lw=1,label='Participant mean',zorder=2);ax.errorbar(x,mean,yerr=sd,fmt='none',ecolor='#34495A',elinewidth=1.4,capsize=5,zorder=3)
 for i,color in enumerate(['#259BCB','#EF943F','#8C5CB5']):
  ax.plot(x,vals[i],'-o',color=color,lw=1.3,markersize=6,label=f'Participant {i+1}',zorder=4)
  for j,(xx,yy) in enumerate(zip(x,vals[i])):
   offset=[(-10,11),(6,-17),(12,13)][i];ax.annotate(f'{yy:.3f}' if metric=='r2' else f'{yy:.2f}',(xx,yy),xytext=offset,textcoords='offset points',ha='center',fontsize=9,color=color)
 for xx,yy in zip(x,mean):ax.text(xx,.55 if metric=='r2' else 1.3,f'{yy:.3f}' if metric=='r2' else f'{yy:.2f}',ha='center',va='center',fontsize=11,fontweight='bold',color='#244B48',zorder=6)
 ax.set_xticks(x,models);ax.set_ylabel(label,fontsize=15);ax.set_xlim(-.5,2.5);ax.set_ylim(0,1.12 if metric=='r2' else 12);ax.grid(axis='y',color='#E4E8ED');ax.set_axisbelow(True);ax.tick_params(length=0)
handles,labels=axs[0].get_legend_handles_labels();legend_map=dict(zip(labels,handles));legend_order=['Participant 1','Participant 2','Participant 3','Participant mean'];fig.legend([legend_map[k] for k in legend_order],legend_order,loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1));fig.subplots_adjust(left=.06,right=.99,bottom=.16,top=.84,wspace=.30)
for ext in ('png','svg'):fig.savefig(out/f'realtime_three_metrics_participant_mean.{ext}',dpi=220,facecolor='white')
(out/'summary.json').write_text(json.dumps(dict(metrics=summary,participant3_range_mm=span,participant3_min_mm=min(truth),participant3_max_mm=max(truth),nrmsedefinition='100 * per-trial RMSE / participant-wide measured aperture range across shared valid frames; then average trials',error_bars='Sample SD of the three participant means',participant3_trials=raw,previous_sources=['outputs/realtime_cube_size_20261129/results.json','Report/Realtime_NRMSE_20261129/results.json']),indent=2),encoding='utf-8');print(json.dumps(dict(summary=summary,p3range=span),indent=2))
