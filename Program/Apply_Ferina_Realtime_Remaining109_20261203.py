from pathlib import Path
import csv,json,shutil
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
R=Path.cwd();src=R/'Data/Ferina_Realtime/three_model_live_20261203_143434_370846';out=src.with_name(src.name+'_cropped183');out.mkdir(exist_ok=True);report=R/'Report/Ferina_Realtime_Crop_20261203';plans=json.loads((report/'remaining109_plan.json').read_text());keys=['predicted_function_mm','predicted_mlp_mm','predicted_lstm_mm']
def write(p,rows):
 if not rows:return
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def process(plan):
 folder=src/plan['trial'];dest=out/('review_required' if plan['flags'] else 'retained')/folder.name;dest.mkdir(parents=True)
 if plan['flags']:
  shutil.copytree(folder,dest,dirs_exist_ok=True);(dest/'crop_review.json').write_text(json.dumps(plan,indent=2));return dict(trial=folder.name,status='review_required',frames=plan['old_frames'])
 with (folder/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 lo,hi=plan['lo'],plan['hi'];kept=[dict(r) for r in rows[lo:hi+1]];t0=float(kept[0]['t_camera'])
 for i,r in enumerate(kept):r.update(original_recording_frame=r['frame'],original_elapsed_s=r['elapsed_s'],frame=str(i),elapsed_s=str(float(r['t_camera'])-t0))
 write(dest/'predictions.csv',kept)
 # Only display indexing changes; all measured values and recorded predictions remain identical.
 assert all(all(a[k]==b[k] for k in a if k not in ('frame','elapsed_s')) for a,b in zip(rows[lo:hi+1],kept))
 for name in ['raw_video.mp4','annotated_video.mp4','synchronized_demo.mp4']:
  cap=cv2.VideoCapture(str(folder/name));fps=cap.get(5);writer=cv2.VideoWriter(str(dest/name),cv2.VideoWriter_fourcc(*'mp4v'),fps,(int(cap.get(3)),int(cap.get(4))));assert writer.isOpened();count=0
  for i in range(hi+1):
   ok,im=cap.read();assert ok
   if i>=lo:writer.write(im);count+=1
  cap.release();writer.release();check=cv2.VideoCapture(str(dest/name));assert int(check.get(7))==len(kept)==count;check.release()
 meta=json.loads((folder/'settings.json').read_text());meta['crop']=dict(source=str(folder),first_original_row=lo,last_original_row=hi,original_elapsed_start=rows[lo]['elapsed_s'],original_elapsed_end=rows[hi]['elapsed_s'],note='Offline crop only. Original initial distance, recorded predictions, timestamp and model state context preserved; no re-inference. Synchronized demo chart retains original time axis.')
 (dest/'settings.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');metrics=[]
 common=[r for r in kept if r['common_valid']=='True' and all(np.isfinite(float(r[k])) for k in ['finger_width_mm',*keys])]
 for k,label in zip(keys,['Function','MLP 5f','LSTM Full']):
  y=np.array([float(r['finger_width_mm']) for r in common]);pr=np.array([float(r[k]) for r in common]);den=np.sum((y-y.mean())**2);metrics.append(dict(model=label,frames=len(y),mae=float(np.mean(abs(pr-y))),rmse=float(np.sqrt(np.mean((pr-y)**2))),r2=float(1-np.sum((pr-y)**2)/den) if den>1e-12 else None))
 write(dest/'metrics_common_frames.csv',metrics);return dict(trial=folder.name,status='cropped',old_frames=len(rows),frames=len(kept),start_original_s=float(rows[lo]['elapsed_s']),end_original_s=float(rows[hi]['elapsed_s']),prediction_frames=len(common))
results=json.loads((out/'crop_manifest.json').read_text())['results']
with ThreadPoolExecutor(max_workers=2) as pool:
 for i,result in enumerate(pool.map(process,plans),1):
  results.append(result)
  if i%15==0:print('Completed',i,'/',len(plans),flush=True)
(out/'crop_manifest.json').write_text(json.dumps(dict(source=str(src),originals_untouched=True,results=results),indent=2),encoding='utf-8');print('OUTPUT',out,flush=True)
