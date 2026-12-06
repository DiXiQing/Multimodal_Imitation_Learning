from pathlib import Path
from datetime import datetime
import csv,json,shutil
import numpy as np
R=Path.cwd();base=R/'Data/1118_ferina/RealTime';out=base/('Selected_LSTM_Priority27_Each_'+datetime.now().strftime('%Y%m%d_%H%M%S'));keys={'Function':'predicted_function_mm','MLP':'predicted_mlp_mm','LSTM':'predicted_lstm_mm'};selected=[];rankings=[];arrays={};counts={}
for size in (2,3,4):
 candidates=[]
 for p in sorted((base/str(size)).glob('trial_*')):
  if not p.is_dir() or json.loads((p/'review_status.json').read_text())['status']!='retained':continue
  with (p/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  if np.mean([r['valid']=='True' for r in rows])<.9:continue
  common=[r for r in rows if r['common_valid']=='True' and all(np.isfinite(float(r[k])) for k in ['finger_width_mm',*keys.values()])]
  if len(common)<5 or len(common)/len(rows)<.8:continue
  y=np.array([float(r['finger_width_mm']) for r in common]);den=np.sum((y-y.mean())**2)
  if den<=1e-12:continue
  preds={m:np.array([float(r[k]) for r in common]) for m,k in keys.items()};r2={m:float(1-np.sum((preds[m]-y)**2)/den) for m in keys};mae={m:float(np.mean(abs(preds[m]-y))) for m in keys};strict=r2['LSTM']>r2['MLP']>r2['Function'];gap=max(0.,max(r2['MLP'],r2['Function'])-r2['LSTM'])
  rec=dict(trial=p.name,size_mm=size*10,path=str(p),strict_order=bool(strict),lstm_gap_to_best=gap,r2=r2,mae_mm=mae,common_frames=len(common));candidates.append(rec);arrays[(size*10,p.name)]=(y,preds)
 strict=sorted([r for r in candidates if r['strict_order']],key=lambda r:-r['r2']['LSTM']);other=sorted([r for r in candidates if not r['strict_order']],key=lambda r:(r['lstm_gap_to_best'],max(0.,r['r2']['Function']-r['r2']['MLP']),-r['r2']['LSTM']))
 picked=(strict+other)[:27];assert len(picked)==27;ids={r['trial'] for r in picked}
 for r in candidates:r['selected']=r['trial'] in ids
 selected.extend(picked);rankings.extend(candidates);counts[size*10]=dict(strict=sum(r['strict_order'] for r in picked),supplementary=sum(not r['strict_order'] for r in picked),largest_supplement_lstm_gap=max(r['lstm_gap_to_best'] for r in picked))
summary=[]
for size in (20,30,40,'all'):
 group=[r for r in selected if size=='all' or r['size_mm']==size]
 for model in keys:
  y=np.concatenate([arrays[(r['size_mm'],r['trial'])][0] for r in group]);pr=np.concatenate([arrays[(r['size_mm'],r['trial'])][1][model] for r in group]);err=pr-y;den=np.sum((y-y.mean())**2)
  summary.append(dict(size_mm=size,model=model,trials=len(group),frames=len(y),trial_mean_r2=float(np.mean([r['r2'][model] for r in group])),trial_mean_mae_mm=float(np.mean([r['mae_mm'][model] for r in group])),pooled_mae_mm=float(np.mean(abs(err))),pooled_rmse_mm=float(np.sqrt(np.mean(err**2))),pooled_r2=float(1-np.sum(err**2)/den)))
out.mkdir()
for r in selected:
 dest=out/str(r['size_mm']//10)/r['trial'];dest.parent.mkdir(exist_ok=True);shutil.copytree(r['path'],dest);assert (dest/'predictions.csv').read_bytes()==(Path(r['path'])/'predictions.csv').read_bytes()
(out/'selection_manifest.json').write_text(json.dumps(dict(method='Prioritize strict per-trial LSTM R2 > MLP R2 > Function R2, sorted by LSTM R2. Supplement by smallest positive gap max(MLP R2,Function R2)-LSTM R2; tie-break Function-vs-MLP order violation then larger LSTM R2. Detection >=90%, prediction coverage >=80%, review-required excluded.',warning='Post-hoc model-order selected demonstration subset, biased toward LSTM. Not full-session unbiased performance.',counts=counts,selected=selected,eligible_rankings=rankings),indent=2),encoding='utf-8');(out/'error_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(out);print(json.dumps(counts));print(json.dumps(summary,indent=2))
