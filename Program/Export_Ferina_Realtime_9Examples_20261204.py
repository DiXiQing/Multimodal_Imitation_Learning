from pathlib import Path
import csv,json,shutil
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd();out=R/'Report/Ferina_Realtime_9Examples_20261204';out.mkdir(parents=True,exist_ok=True);selected=[];keys=['predicted_function_mm','predicted_mlp_mm','predicted_lstm_mm'];cache={}
for size in (2,3,4):
 candidates=[]
 for p in sorted((R/f'Data/1118_ferina/RealTime/{size}').glob('trial_*')):
  if not p.is_dir():continue
  with (p/'predictions.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
  t=np.array([float(r['t_camera']) for r in rows]);t-=t[0];actual=np.array([float(r['finger_width_mm']) if r['valid']=='True' else np.nan for r in rows]);pred=np.array([[float(r[k]) for k in keys] for r in rows]);valid=np.array([r['common_valid']=='True' for r in rows])&np.isfinite(actual)&np.isfinite(pred).all(axis=1);idx=np.flatnonzero(valid)
  if len(idx)<5 or not valid[idx[0]:idx[-1]+1].all():continue
  mae=float(np.mean(abs(pred[valid,2]-actual[valid])));cache[p.name]=(t,actual,pred);candidates.append(dict(trial=p.name,path=str(p),size_mm=size*10,duration_s=float(t[-1]-t[4]),lstm_mae_mm=mae,initial_distance_mm=float(rows[0]['index_mcp_object_distance_mm'])))
 candidates.sort(key=lambda r:r['duration_s'])
 for row,indices in enumerate(np.array_split(np.arange(len(candidates)),3)):
  block=[candidates[int(i)] for i in indices];median=float(np.median([r['lstm_mae_mm'] for r in block]));rec=min(block,key=lambda r:abs(r['lstm_mae_mm']-median));rec['row']=row;rec['duration_group']=['Short','Medium','Long'][row];selected.append(rec)
labels=['Measured','Function','MLP 5f','LSTM Full'];colors=['#222222','#3485b8','#e59a32','#519e58'];max_time=max(cache[r['trial']][0][-1] for r in selected);xmax=np.ceil(max_time*2)/2;maxap=max(np.nanmax(cache[r['trial']][1]) for r in selected);ymax=np.ceil(max(80,maxap+5)/10)*10
fig,axes=plt.subplots(3,3,figsize=(14,8.5),sharex=True,sharey=True)
def draw(ax,rec):
 t,a,p=cache[rec['trial']]
 for y,label,c in zip([a,*p.T],labels,colors):ax.plot(t,y,color=c,lw=1.35,label=label)
 ax.set(xlim=(0,xmax),ylim=(0,ymax));ax.grid(alpha=.18);ax.set_title(f"{rec['size_mm']} mm | {rec['duration_s']:.2f} s",fontsize=11)
 ax.set_xlabel('Time (s)',fontsize=9);ax.set_ylabel('Grip aperture (mm)',fontsize=9);ax.tick_params(labelsize=8)
for rec in selected:
 ax=axes[rec['row'],rec['size_mm']//10-2];draw(ax,rec);dest=out/f"{rec['duration_group']}_{rec['size_mm']}mm_{rec['trial']}";dest.mkdir(exist_ok=True)
 single,aa=plt.subplots(figsize=(6,3.5));draw(aa,rec);aa.legend(fontsize=8,ncol=2);single.tight_layout();single.savefig(dest/'prediction_curves.png',dpi=180);single.savefig(dest/'prediction_curves.svg');plt.close(single)
 for file in ['synchronized_demo.mp4','predictions.csv','settings.json']:
  src=Path(rec['path'])/file
  if src.exists():shutil.copy2(src,dest/file)
 rec['export_folder']=str(dest.resolve())
handles,_=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False);fig.tight_layout(rect=(0,0,1,.95))
for ext in ('png','svg'):fig.savefig(out/f'nine_prediction_examples.{ext}',dpi=210)
plt.close(fig)
# Slide-like preview: a still from a selected demo above the nine examples.
rec=next(r for r in selected if r['row']==1 and r['size_mm']==30);cap=cv2.VideoCapture(str(Path(rec['path'])/'synchronized_demo.mp4'));n=int(cap.get(7));cap.set(0 if False else cv2.CAP_PROP_POS_FRAMES,max(0,n-2));ok,frame=cap.read();cap.release();assert ok
slide=plt.figure(figsize=(13.33,10));gs=slide.add_gridspec(4,3,height_ratios=[2.4,1,1,1],hspace=.65,wspace=.2,left=.07,right=.97,bottom=.07,top=.88);videoax=slide.add_subplot(gs[0,:]);videoax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));videoax.axis('off')
for r in selected:draw(slide.add_subplot(gs[r['row']+1,r['size_mm']//10-2]),r)
slide.text(.06,.94,'Real-Time Examples',fontsize=28,fontweight='bold');slide.legend(handles,labels,loc='upper center',bbox_to_anchor=(.66,.59),ncol=4,fontsize=9,frameon=False);slide.savefig(out/'report_layout_preview.png',dpi=170);plt.close(slide)
(out/'selected_examples.json').write_text(json.dumps(dict(method='Within each size, divide trials into duration tertiles; select trial nearest the median LSTM MAE in each tertile, excluding internal prediction gaps. Based on currently retained 81 trials.',examples=selected),indent=2),encoding='utf-8');print(json.dumps([dict(size=r['size_mm'],group=r['duration_group'],trial=r['trial'],duration=round(r['duration_s'],2),mae=round(r['lstm_mae_mm'],2)) for r in selected],indent=2));print(out.resolve())
