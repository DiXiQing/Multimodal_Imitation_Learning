import csv,json,numpy as np
from pathlib import Path
base=Path('Data/1101_D/Realtime/LSTM_Best_3');out=Path('Report/Realtime_NRMSE_20261129/Audit');out.mkdir(exist_ok=True)
read=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
metrics=read(base/'selected81_updated_metrics.csv');audit=[]
for m in metrics:
 if m['model']!='Function':continue
 paths=list(base.rglob(m['trial']+'/predictions.csv'));direct=base/str(int(m['cube_mm'])//10)/m['trial']/'predictions.csv';p=direct if direct.exists() else paths[0]
 rr=read(p)
 if m['source']=='Replay':
  for r in rr:
   r['common_valid']=r.get('replay_valid','')
   for a,b in [('predicted_function_mm','replay_function_mm'),('predicted_mlp_mm','replay_mlp_mm'),('predicted_lstm_mm','replay_lstm_mm')]:r[a]=r.get(b,'')
 valid=[r for r in rr if r.get('valid','').lower() in ['true','1'] and r.get('common_valid','').lower() in ['true','1'] and all(r.get(k,'') and np.isfinite(float(r[k])) for k in ['finger_width_mm','predicted_function_mm','predicted_mlp_mm','predicted_lstm_mm'])]
 y=np.array([float(r['finger_width_mm']) for r in valid]);pred=np.array([float(r['predicted_function_mm']) for r in valid]);rmse=float(np.sqrt(np.mean((y-pred)**2)));stored=float(m['RMSE (mm)']);n=int(m['frames']);best=(1e9,None,None)
 if len(valid)>=n:
  for i in range(len(valid)-n+1):
   v=float(np.sqrt(np.mean((y[i:i+n]-pred[i:i+n])**2)));delta=abs(v-stored)
   if delta<best[0]:best=(delta,i,v)
 audit.append(dict(trial=m['trial'],cube_mm=m['cube_mm'],stored_frames=n,current_frames=len(valid),stored_rmse=stored,current_rmse=rmse,difference=rmse-stored,best_window_error=best[0],best_window_start=best[1],path=str(p)))
with (out/'trial_audit_correct_prediction_columns.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
bad=[r for r in audit if abs(r['difference'])>1e-8];print('total',len(audit),'mismatch',len(bad),'backup_paths',sum('backup' in r['path'] for r in audit));print(json.dumps(bad,indent=2))
