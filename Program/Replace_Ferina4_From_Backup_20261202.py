import json,csv
from pathlib import Path
from datetime import datetime
R=Path.cwd();base=R/'Data/1118_ferina/4';report=R/'Report/Ferina_Current_Diversity_20261202';data=json.loads((report/'backup_40mm_comparison.json').read_text());candidates={r['trial']:dict(r,path=str(base/r['trial']),origin='current') for r in data['current_lowest']}
# Load all current scores calculated against the fixed 200-trial reference.
exec((R/'Program/Check_Ferina4_Backup_R2_20261202.py').read_text(encoding='utf-8-sig').split('current=[dict')[0])
candidates={p.parent.name:dict(trial=p.parent.name,r2=score(p),path=str(p.parent),origin='current') for p in base.glob('2026*/camera.csv')}
for p in (base/'backup').iterdir():
 paths=[p/'camera.csv'] if p.name.startswith('2026') else list(p.glob('2026*/camera.csv')) if p.name.startswith('r2_top200_') else []
 for f in paths:
  if not f.is_file() or f.parent.name in candidates:continue
  candidates[f.parent.name]=dict(trial=f.parent.name,r2=score(f),path=str(f.parent),origin='backup')
ranked=sorted(candidates.values(),key=lambda r:r['r2'] if r['r2'] is not None else -float('inf'),reverse=True);selected=ranked[:200];selected_ids={r['trial'] for r in selected};incoming=[r for r in selected if r['origin']=='backup'];outgoing=[r for r in ranked[200:] if r['origin']=='current'];assert len(incoming)==len(outgoing)
stamp=datetime.now().strftime('%Y%m%d_%H%M%S');dest=base/'backup'/('r2_replacement_'+stamp);dest.mkdir();manifest=dict(reference='Fixed mean of 200 current trials before replacement; not recalculated after selection',incoming=incoming,outgoing=outgoing,candidates=len(ranked),retained=200,cutoff=selected[-1]['r2'])
for r in outgoing:
 src=Path(r['path']).resolve();dst=dest/r['trial'];assert src.parent==base.resolve() and dst.resolve().is_relative_to(base.resolve()) and not dst.exists();src.rename(dst)
for r in incoming:
 src=Path(r['path']).resolve();dst=base/r['trial'];assert src.is_relative_to((base/'backup').resolve()) and not dst.exists();src.rename(dst)
assert len(list(base.glob('2026*/camera.csv')))==200
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest,indent=2))
