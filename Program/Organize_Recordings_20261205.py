from pathlib import Path
import csv,json,hashlib
R=Path(__file__).resolve().parents[1];destroot=R/'Data/1205_Collected';report=R/'Report/Segmentation_20261205';manifest=[];counts={2:dict(total=0,review=0),3:dict(total=0,review=0),4:dict(total=0,review=0)}
for source in sorted((R/'Data/TopView').glob('*20261205*')):
 if not source.is_dir():continue
 generated=source/'grasp_segments';summary=generated/'summary.json'
 if not summary.exists():
  status=json.loads((report/'batch_status.json').read_text());rec=next(r for r in status if r['source']==source.name);assert rec['status']=='no_candidates',(source,rec);continue
 entries=json.loads(summary.read_text());validation=json.loads((generated/'validation.json').read_text());assert validation['originals_unchanged'] and validation['all_frame_counts_match']
 correction='Color_black_Size_3cm' in source.name;size=4 if correction or 'Size_4cm' in source.name else 2 if 'Size_2cm' in source.name else 3
 for entry in entries:
  src=generated/entry['relative_folder'];review=bool(entry['review_flags']);name=src.name;dst=destroot/str(size)/('review_segments' if review else '')/name;assert src.resolve().is_relative_to((R/'Data/TopView').resolve()) and dst.resolve().is_relative_to(destroot.resolve()) and not dst.exists();dst.parent.mkdir(parents=True,exist_ok=True)
  if correction:
   csvpath=src/'camera.csv';before=hashlib.sha256(csvpath.read_bytes()).hexdigest()
   with csvpath.open(encoding='utf-8-sig',newline='') as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
   for r in rows:
    r['size_cm']='4.0'
    if 'object_id' in r:r['object_id']='black_4cm'
   with csvpath.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
   settings=json.loads((src/'settings.json').read_text(encoding='utf-8-sig'));settings['size_cm']=4.;settings['object_id']='black_4cm';settings['size_label_correction']=dict(original_size_cm=3,actual_size_cm=4,reason='User confirmed 30mm black recordings are actually 40mm black',original_recording=str(source));(src/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
   entry['size_label_correction']=dict(original_size_cm=3,actual_size_cm=4,export_csv_before_sha256=before,changed_columns=['size_cm','object_id'],measurement_columns_unchanged=True)
  entry['recording_source']=str(source);entry['actual_size_cm']=size;entry['relative_folder']=str(dst.relative_to(destroot));(src/'segment.json').write_text(json.dumps(entry,indent=2),encoding='utf-8');src.rename(dst);assert (dst/'camera.csv').exists();counts[size]['total']+=1;counts[size]['review']+=int(review);manifest.append(dict(source=str(source),destination=str(dst),trial=name,size_cm=size,review_required=review,label_corrected=correction))
 for name in ['summary.json','validation.json','combined_overlays.png','segment_boundaries.jpg','detection_review.json']:
  if (generated/name).exists():
   import shutil
   rd=destroot/'recording_reports'/source.name;rd.mkdir(parents=True,exist_ok=True);shutil.copy2(generated/name,rd/name)
(destroot/'organization_manifest.json').write_text(json.dumps(dict(counts=counts,trials=manifest,original_recordings_preserved=True),indent=2),encoding='utf-8');print(json.dumps(counts,indent=2));print('DESTINATION',destroot)
