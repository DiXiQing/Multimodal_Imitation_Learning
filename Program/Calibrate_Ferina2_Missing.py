import csv,json,shutil,sys,hashlib
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parents[1];base=root/'Data/1118_ferina/2';out=root/'Report/Calibration_Ferina2'/datetime.now().strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
sys.path.insert(0,str(root/'tool'));from plot_trial_distance_aperture import export_distance_aperture
pairs=[('finger_width','finger_width_mm'),('hand_object_distance','hand_object_distance_mm'),('hand_object_signed_distance','hand_object_signed_distance_mm'),('index_mcp_object_distance','index_mcp_object_distance_mm'),('wrist_object_distance','wrist_object_distance_mm'),('index_mcp_velocity_px_s','index_mcp_velocity_mm_s'),('index_mcp_approach_speed_px_s','index_mcp_approach_speed_mm_s')]
changed=[]
for settings in sorted(base.rglob('settings.json')):
 if 'backup' in settings.relative_to(base).parts:continue
 meta=json.loads(settings.read_text(encoding='utf-8-sig'))
 if (meta.get('pixel_calibration') or {}).get('mm_per_px'):continue
 folder=settings.parent;backup=out/folder.relative_to(base);backup.mkdir(parents=True)
 for name in ['settings.json','camera.csv','segment.json','distance_aperture_normalized.png','distance_aperture_normalized.svg']:
  if (folder/name).exists():shutil.copy2(folder/name,backup/name)
 with (folder/'camera.csv').open(encoding='utf-8-sig',newline='') as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
 original=[dict(r) for r in rows]
 for r in rows:
  r['mm_per_px']='1.2'
  for px,mm in pairs:
   if mm not in fields:fields.append(mm)
   r[mm]=str(float(r[px])*1.2) if r.get(px) else ''
 with (folder/'camera.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 meta['pixel_calibration']=dict(mm_per_px=1.2,method='Retrospective manual calibration supplied by user',applied_at=datetime.now().isoformat(),original_pixel_calibration=None)
 (folder/'settings.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 segment=json.loads((folder/'segment.json').read_text(encoding='utf-8-sig'));segment.update(mm_per_px=1.2,unit='mm',distance_column='index_mcp_object_distance_mm',aperture_column='finger_width_mm');segment['calibration_update']=dict(backup=str(backup),source='User specified 1.2 mm/px; raw px fields unchanged')
 (folder/'segment.json').write_text(json.dumps(segment,indent=2),encoding='utf-8')
 for old,new in zip(original,rows):
  assert all(old[k]==new[k] for k in old if k not in [mm for _,mm in pairs]+['mm_per_px'])
 export_distance_aperture(rows,folder,'mm');changed.append(str(folder.relative_to(base)))
print('Updated',len(changed),flush=True)
(out/'manifest.json').write_text(json.dumps(dict(mm_per_px=1.2,trials=changed,raw_px_unchanged=True,original_recording_unchanged=True),indent=2),encoding='utf-8')
sys.path.insert(0,str(root/'Program'));import Review
trials=Review.read_trials(base);print('Review read OK:',len(trials),'direct trials; review_segments remain separate');print('Backup:',out)
