import csv,json,numpy as np
from pathlib import Path
out=Path('Report/Realtime_NRMSE_20261129');out.mkdir(exist_ok=True)
configs=[('Participant 1 (D1)',Path('Data/1101_D/Realtime/LSTM_Best_3'),'selected81_updated_metrics.csv','cube_mm'),('Participant 2 (Song)',Path('Data/1115_Song/Realtime'),'Combined_81/per_trial_metrics.csv','size_mm')]
results=[];ranges=[]
for person,base,metricfile,sizekey in configs:
 metrics=list(csv.DictReader((base/metricfile).open(encoding='utf-8-sig')));truth=[];errors=[];used=[]
 for m in metrics:
  if m['model']!='Function':continue
  path=base/str(int(m[sizekey])//10)/m['trial']/'predictions.csv'
  if not path.exists():
   matches=list(base.rglob(m['trial']+'/predictions.csv'));assert len(matches)==1,matches;path=matches[0]
  rr=list(csv.DictReader(path.open(encoding='utf-8-sig')))
  if m.get('source')=='Replay':
   for r in rr:
    r['common_valid']=r.get('replay_valid','')
    for a,b in [('predicted_function_mm','replay_function_mm'),('predicted_mlp_mm','replay_mlp_mm'),('predicted_lstm_mm','replay_lstm_mm')]:r[a]=r.get(b,'')
  valid=[r for r in rr if r.get('valid','').lower() in ['true','1'] and r.get('common_valid','').lower() in ['true','1'] and all(r.get(k,'').strip() and np.isfinite(float(r[k])) for k in ['finger_width_mm','predicted_function_mm','predicted_mlp_mm','predicted_lstm_mm'])]
  y=np.array([float(r['finger_width_mm']) for r in valid]);truth.extend(y)
  assert len(valid)==int(m['frames']),(person,m['trial'])
  for model,col in [('Function','predicted_function_mm'),('MLP 5f','predicted_mlp_mm'),('LSTM Full','predicted_lstm_mm')]:
   stored=next(q for q in metrics if q['trial']==m['trial'] and q['model']==model)
   actual=float(np.sqrt(np.mean((y-np.array([float(r[col]) for r in valid]))**2)))
   assert abs(actual-float(stored.get('RMSE (mm)',stored.get('rmse'))))<1e-8,(person,m['trial'],model)
  rmse=np.sqrt(np.mean((y-np.array([float(r['predicted_function_mm']) for r in valid]))**2));errors.append(abs(rmse-float(m.get('RMSE (mm)',m.get('rmse')))));used.append(str(path))
 low,high=min(truth),max(truth);span=high-low;ranges.append(dict(participant=person,d_min_mm=low,d_max_mm=high,range_mm=span,n_trials=81,n_common_frames=len(truth),max_rmse_recompute_difference=max(errors)))
 for model in ['Function','MLP 5f','LSTM Full']:
  vals=np.array([float(r.get('RMSE (mm)',r.get('rmse'))) for r in metrics if r['model']==model]);normalized=100*vals/span
  results.append(dict(participant=person,model=model,n_trials=len(vals),rmse_mean_mm=float(vals.mean()),rmse_sd_mm=float(vals.std(ddof=1)),range_mm=span,nrmse_mean_pct=float(normalized.mean()),nrmse_sd_pct=float(normalized.std(ddof=1))))
print(json.dumps(dict(ranges=ranges,results=results),indent=2))
for name,rr in [('ranges',ranges),('nrmse_summary',results)]:
 with (out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
(out/'results.json').write_text(json.dumps(dict(ranges=ranges,results=results),indent=2),encoding='utf-8')

