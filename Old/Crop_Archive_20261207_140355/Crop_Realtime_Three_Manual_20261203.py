from pathlib import Path
from datetime import datetime
import csv,json,shutil
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path('Data/1118_ferina/RealTime/2').resolve();backup=base/'backup'/('manual_crop_'+datetime.now().strftime('%Y%m%d_%H%M%S'));backup.mkdir(parents=True);plan={'trial_20261203_143857_722867':(1.9,999),'trial_20261203_143449_071700':(2.45,4.85),'trial_20261203_145249_311923':(.8,999)};fig,axes=plt.subplots(3,1,figsize=(10,10));manifest=[]
for ax,(name,(lo,hi)) in zip(axes,plan.items()):
 folder=base/name
 with (folder/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:reader=csv.DictReader(f);rows=list(reader)
 t=np.array([float(r['elapsed_s']) for r in rows]);ids=np.flatnonzero((t>=lo)&(t<=hi));first,last=int(ids[0]),int(ids[-1]);kept=[dict(r) for r in rows[first:last+1]];stage=backup/(name+'_prepared');stage.mkdir();origin=float(kept[0]['t_camera'])
 for i,r in enumerate(kept):
  r.setdefault('original_recording_frame',r['frame']);r.setdefault('original_elapsed_s',r['elapsed_s']);r['frame']=str(i);r['elapsed_s']=str(float(r['t_camera'])-origin)
 with (stage/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(kept[0]));w.writeheader();w.writerows(kept)
 for video in ['raw_video.mp4','annotated_video.mp4','synchronized_demo.mp4']:
  cap=cv2.VideoCapture(str(folder/video));writer=cv2.VideoWriter(str(stage/video),cv2.VideoWriter_fourcc(*'mp4v'),cap.get(5),(int(cap.get(3)),int(cap.get(4))));assert writer.isOpened()
  for i in range(last+1):
   ok,im=cap.read();assert ok
   if i>=first:writer.write(im)
  cap.release();writer.release();check=cv2.VideoCapture(str(stage/video));n=0
  while True:
   ok,_=check.read()
   if not ok:break
   n+=1
  check.release();assert n==len(kept)
 for filename in ['settings.json','review_status.json','crop_review.json']:
  if (folder/filename).exists():shutil.copy2(folder/filename,stage/filename)
 meta=json.loads((stage/'settings.json').read_text());meta['manual_crop']=dict(start_s=float(t[first]),end_s=float(t[last]),backup=str(backup/name),predictions_unchanged=True,normalization='Original real-time L0 retained; no re-inference');(stage/'settings.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 metrics=[];keys=['predicted_function_mm','predicted_mlp_mm','predicted_lstm_mm'];common=[r for r in kept if r['common_valid']=='True' and all(np.isfinite(float(r[k])) for k in ['finger_width_mm',*keys])]
 for label,k in zip(['Function','MLP 5f','LSTM Full'],keys):
  y=np.array([float(r['finger_width_mm']) for r in common]);p=np.array([float(r[k]) for r in common]);den=np.sum((y-y.mean())**2);metrics.append(dict(model=label,frames=len(y),mae=float(np.mean(abs(p-y))),rmse=float(np.sqrt(np.mean((p-y)**2))),r2=float(1-np.sum((p-y)**2)/den) if den>1e-12 else None))
 with (stage/'metrics_common_frames.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
 assert all(all(a[k]==b[k] for k in a if k not in ('frame','elapsed_s')) for a,b in zip(rows[first:last+1],kept));assert folder.resolve().parent==base and (backup/name).resolve().is_relative_to(base);folder.rename(backup/name)
 try:stage.rename(folder)
 except Exception:(backup/name).rename(folder);raise
 a=np.array([float(r['finger_width_mm']) for r in rows]);ax.plot(t,a,color='0.7',label='Before');ax.plot(t[first:last+1],a[first:last+1],color='#e64b35',label='Retained');ax.axvline(t[first],color='red',ls='--');ax.axvline(t[last],color='red',ls='--');ax.set(title=name,xlabel='Time before crop (s)',ylabel='Grip aperture (mm)');ax.grid(alpha=.2);ax.legend();manifest.append(dict(trial=name,old_frames=len(rows),new_frames=len(kept),start_s=float(t[first]),end_s=float(t[last])))
fig.tight_layout();fig.savefig(backup/'comparison.png',dpi=160);(backup/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(backup);print(manifest)
