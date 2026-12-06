from pathlib import Path
import csv,json,shutil
from datetime import datetime
import numpy as np
R=Path.cwd();base=R/'Data/1118_ferina/RealTime';out=base/('Selected_Best27_Each_'+datetime.now().strftime('%Y%m%d_%H%M%S'));keys={'Function':'predicted_function_mm','MLP':'predicted_mlp_mm','LSTM':'predicted_lstm_mm'};rankings=[];selected=[];arrays={}
for size in (2,3,4):
 candidates=[]
 for p in sorted((base/str(size)).glob('trial_*')):
  if not p.is_dir():continue
  status=json.loads((p/'review_status.json').read_text())['status']
  with (p/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  valid=np.array([r['valid']=='True' for r in rows]);common=np.array([r['common_valid']=='True' and all(np.isfinite(float(r[k])) for k in ['finger_width_mm',*keys.values()]) for r in rows]);y=np.array([float(r['finger_width_mm']) for r in rows])[common];pred={m:np.array([float(r[k]) for r in rows])[common] for m,k in keys.items()}
  eligible=status=='retained' and valid.mean()>=.9 and common.mean()>=.8 and len(y)>=5
  maes={m:float(np.mean(abs(pred[m]-y))) if len(y) else None for m in keys}
  rec=dict(trial=p.name,size_mm=size*10,path=str(p),status=status,rows=len(rows),common_frames=len(y),detection_coverage=float(valid.mean()),prediction_coverage=float(common.mean()),eligible=bool(eligible),mae_by_model=maes,ranking_mean_mae=float(np.mean(list(maes.values()))) if len(y) else None)
  candidates.append(rec);arrays[(size*10,p.name)]=(y,pred)
 eligible=sorted([r for r in candidates if r['eligible']],key=lambda r:(r['ranking_mean_mae'],r['trial']));assert len(eligible)>=27,(size,len(eligible))
 picked={r['trial'] for r in eligible[:27]}
 for r in candidates:r['selected']=r['trial'] in picked
 selected.extend(eligible[:27]);rankings.extend(candidates)
print('Eligible:',{s:sum(r['eligible'] for r in rankings if r['size_mm']==s) for s in (20,30,40)},flush=True)
previous=sorted(base.glob('Selected_Best27_Each_*'))
if previous and not (previous[-1]/'error_summary.json').exists():out=previous[-1]
out.mkdir(exist_ok=True);summary=[]
for size in (20,30,40,'all'):
 group=[r for r in selected if size=='all' or r['size_mm']==size]
 for model in keys:
  yy=np.concatenate([arrays[(r['size_mm'],r['trial'])][0] for r in group]);pp=np.concatenate([arrays[(r['size_mm'],r['trial'])][1][model] for r in group]);err=pp-yy;den=np.sum((yy-yy.mean())**2);trial_maes=[r['mae_by_model'][model] for r in group]
  summary.append(dict(size_mm=size,model=model,trials=len(group),frames=len(yy),pooled_mae_mm=float(np.mean(abs(err))),pooled_rmse_mm=float(np.sqrt(np.mean(err**2))),pooled_r2=float(1-np.sum(err**2)/den) if den>1e-12 else None,trial_mean_mae_mm=float(np.mean(trial_maes)),trial_sd_mae_mm=float(np.std(trial_maes,ddof=1))))
for r in selected:
 dest=out/str(r['size_mm']//10)/r['trial'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(r['path'],dest,dirs_exist_ok=True);assert (dest/'predictions.csv').read_bytes()==(Path(r['path'])/'predictions.csv').read_bytes()
(out/'selection_manifest.json').write_text(json.dumps(dict(method='Lowest equal-weight mean MAE across Function, MLP and LSTM on their shared valid frames; exclude review-required, detection<90%, prediction coverage<80%, fewer than 5 common frames',interpretation='Post-hoc best-case subset selected on observed errors. Not an unbiased estimate of full-session performance.',rankings=rankings,selected=selected),indent=2),encoding='utf-8');(out/'error_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print('OUTPUT',out);print(json.dumps(summary,indent=2))
