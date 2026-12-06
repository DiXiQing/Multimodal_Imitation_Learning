import csv,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
R=Path.cwd();root=R/'Data/Ferina_Realtime/three_model_live_20261203_143434_370846';out=R/'Report/Ferina_Realtime_Audit_20261203';out.mkdir(parents=True,exist_ok=True)
keys=['predicted_function_mm','predicted_mlp_mm','predicted_lstm_mm'];results=[];video_jobs=[]
for folder in sorted(p for p in root.glob('trial_*') if p.is_dir()):
 rec=dict(trial=folder.name,errors=[],warnings=[])
 try:
  with (folder/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:rd=csv.DictReader(f);fields=rd.fieldnames;rows=list(rd)
  if not rows:raise ValueError('empty CSV')
  assert all(None not in r and all(v is not None for v in r.values()) for r in rows),'malformed CSV row'
  metadata=json.loads((folder/'settings.json').read_text());rec['size_mm']=metadata['size_cm']*10
  vals=lambda k:np.array([float(r[k]) for r in rows]);t=vals('t_camera');frame=vals('frame');src=vals('source_frame');dt=np.diff(t);valid=np.array([r['valid']=='True' for r in rows]);common=np.array([r['common_valid']=='True' for r in rows]);expected=np.zeros(len(rows),bool);run=0
  assert np.all(np.isfinite(t)) and np.all(dt>0),'nonmonotonic timestamps'
  assert np.array_equal(frame,np.arange(len(rows))) and np.all(np.diff(src)==1),'noncontiguous frames'
  for i,r in enumerate(rows):
   if not valid[i]:run=0;continue
   if i and dt[i-1]>.1:run=0
   run+=1;expected[i]=run>=5
  if not np.array_equal(common,expected):rec['errors'].append('prediction support differs from valid contiguous five-frame rule')
  for key in keys:
   if not np.isfinite(vals(key)[common]).all():rec['errors'].append('nonfinite predictions on common frames: '+key)
  d=vals('index_mcp_object_distance_mm');scale=vals('mm_per_px');geom=np.hypot(vals('index_mcp_x')-vals('object_x'),vals('index_mcp_y')-vals('object_y'))*scale
  if not np.allclose(d[valid],geom[valid],rtol=1e-5,atol=1e-4):rec['errors'].append('distance/coordinate mismatch')
  ap=vals('finger_width_mm');ag=np.hypot(vals('thumb_x')-vals('index_x'),vals('thumb_y')-vals('index_y'))*scale;m=np.isfinite(ap)&np.isfinite(ag)
  if not np.allclose(ap[m],ag[m],rtol=1e-5,atol=1e-4):rec['errors'].append('aperture/coordinate mismatch')
  rec.update(rows=len(rows),duration_s=float(t[-1]-t[0]),observed_fps=float((len(t)-1)/(t[-1]-t[0])),valid_frames=int(valid.sum()),prediction_frames=int(common.sum()),valid_percent=float(valid.mean()*100),prediction_percent=float(common.mean()*100),eligible_frames=int(expected.sum()),gaps_gt100ms=int((dt>.1).sum()),max_gap_ms=float(dt.max()*1000),aperture_min=float(np.nanmin(ap)),aperture_max=float(np.nanmax(ap)))
  if valid.mean()<.9:rec['warnings'].append('detection coverage below 90%')
  if common.mean()<.8:rec['warnings'].append('prediction coverage below 80%')
  if (dt>.1).any():rec['warnings'].append('gaps over 100ms reset model input')
  if not common.any():rec['warnings'].append('NO usable prediction frames')
  for name in ['timing_and_coverage.json','metrics_common_frames.csv','prediction_comparison.png','metrics_comparison.png']:
   if not (folder/name).is_file():rec['errors'].append('missing '+name)
  if (folder/'timing_and_coverage.json').exists():
   diag=json.loads((folder/'timing_and_coverage.json').read_text());assert diag['saved_frames']==len(rows),'diagnostic frame count mismatch'
  for name in ['raw_video.mp4','annotated_video.mp4','synchronized_demo.mp4']:video_jobs.append((folder/name,len(rows),rec))
 except Exception as exc:rec['errors'].append(str(exc))
 results.append(rec)
def check(job):
 p,n,rec=job;cap=cv2.VideoCapture(str(p));count=0;opened=cap.isOpened();fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(3));h=int(cap.get(4))
 if opened:
  while True:
   ok,im=cap.read()
   if not ok:break
   count+=1
 cap.release();return rec,p.name,dict(opened=opened,decoded_frames=count,expected_rows=n,fps=fps,width=w,height=h,bytes=p.stat().st_size if p.exists() else 0)
with ThreadPoolExecutor(max_workers=3) as pool:
 for rec,name,info in pool.map(check,video_jobs):
  rec.setdefault('videos',{})[name]=info
  if not info['opened'] or info['decoded_frames']!=info['expected_rows']:rec['errors'].append('video decode/frame mismatch: '+name)
summary=dict(session=str(root),trials=len(results),groups={str(size):sum(r.get('size_mm')==size for r in results) for size in (20,30,40)},errors=sum(bool(r['errors']) for r in results),warnings=sum(bool(r['warnings']) for r in results),total_rows=sum(r.get('rows',0) for r in results),no_predictions=[r['trial'] for r in results if r.get('prediction_frames',0)==0],below90_detection=[dict(trial=r['trial'],percent=round(r['valid_percent'],1)) for r in results if r.get('valid_percent',100)<90],below80_prediction=[dict(trial=r['trial'],percent=round(r['prediction_percent'],1)) for r in results if r.get('prediction_percent',100)<80],missing_or_corrupt=[dict(trial=r['trial'],errors=r['errors']) for r in results if r['errors']])
(out/'audit.json').write_text(json.dumps(dict(summary=summary,trials=results),indent=2),encoding='utf-8');print(json.dumps(summary,indent=2),flush=True)
