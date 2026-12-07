import csv,json,shutil,sys
from pathlib import Path
from datetime import datetime
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd();sys.path.insert(0,str(R/'tool'));from plot_trial_distance_aperture import export_distance_aperture
base=R/'Data/1118_ferina/2';backup=base/'backup'/('manual_tail_crop_'+datetime.now().strftime('%Y%m%d_%H%M%S'));backup.mkdir();results=[];fig,axes=plt.subplots(2,2,figsize=(12,7))
for j,name in enumerate(['20261126_143922']):
 folder=base/name
 with (folder/'camera.csv').open(encoding='utf-8-sig',newline='') as f:rd=csv.DictReader(f);fields=rd.fieldnames;rows=list(rd)
 meta=json.loads((folder/'segment.json').read_text());times=np.array([float(r['t_camera']) for r in rows]);t=times-times[4];n=int(np.searchsorted(t,2.0,side='right'));kept=rows[:n];assert 5<n<len(rows)
 mapping=meta['time_resampling']['nearest_source_frames'];assert len(mapping)==len(rows);stage=backup/(name+'_prepared');stage.mkdir();(stage/'frames').mkdir();shutil.copy2(folder/'settings.json',stage/'settings.json')
 with (stage/'camera.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(kept)
 writer=None
 for i,sourceframe in enumerate(mapping[:n]):
  src=folder/'frames'/f'frame_{sourceframe:06d}.jpg';assert src.exists();dst=stage/'frames'/f"frame_{int(kept[i]['frame']):06d}.jpg";shutil.copy2(src,dst)
  im=cv2.imread(str(src));assert im is not None
  if writer is None:writer=cv2.VideoWriter(str(stage/'grasp_video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),(n-1)/(times[n-1]-times[0]),(im.shape[1],im.shape[0]));assert writer.isOpened()
  writer.write(im)
 writer.release();cap=cv2.VideoCapture(str(stage/'grasp_video.mp4'));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n;cap.release()
 meta['time_resampling']['nearest_source_frames']=mapping[:n];meta['time_resampling']['effective_duration_s']=float(t[n-1]);meta['time_resampling']['media_timeline']='Resampled video and frames follow CSV rows using nearest original-source frame mapping; images are unmodified source frames.'
 meta.update(frames=n,end_row=int(meta['start_row'])+n-1,source_end_frame=mapping[n-1],duration_s=float(times[n-1]-times[0]),relative_folder=name)
 meta['manual_tail_crop']=dict(cutoff_from_fifth_frame_s=2.0,actual_last_time_from_fifth_frame_s=float(t[n-1]),backup=str(backup/name),measurement_values_unchanged=True)
 (stage/'segment.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');export_distance_aperture(kept,stage,'mm')
 for col,key in enumerate(['index_mcp_object_distance_mm','finger_width_mm']):
  y=[float(r[key]) for r in rows];ax=axes[j,col];ax.plot(t,y,color='0.7',label='Before');ax.plot(t[:n],y[:n],color='#e64b35',label='Retained');ax.axvline(2.0,color='red',ls='--');ax.set(title=name,xlabel='Time from fifth frame (s)',ylabel=key);ax.grid(alpha=.2);ax.legend()
 assert all(r==q for r,q in zip(rows,kept));folder.rename(backup/name)
 try:stage.rename(folder)
 except Exception:(backup/name).rename(folder);raise
 results.append(dict(trial=name,old_frames=len(rows),new_frames=n,last_time_from_fifth_frame=float(t[n-1])))
axes[1,0].set_visible(False);axes[1,1].set_visible(False);fig.tight_layout();fig.savefig(backup/'comparison.png',dpi=160);(backup/'manifest.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(backup);print(results)
