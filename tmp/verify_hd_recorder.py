import sys,multiprocessing,csv,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'Program'))
import Record_HD_LSTM as h
import numpy as np
if __name__=='__main__':
 multiprocessing.freeze_support()
 t=h.Trial(Path('tmp/hd_smoke'),4,320,240,30,{'pixel_calibration':{'mm_per_px':1.2}})
 for i in range(8):
  t.save(np.zeros((240,320,3),dtype=np.uint8),None,100+i/30,20,100,np.array([30.,30.]),np.array([180.,100.]),np.array([200.,100.]),'detected',np.array([220.-i*5,100.]),np.array([250.,110.]),0,.13)
 t.close();t.p.join(60)
 assert t.p.exitcode==0,t.p.exitcode
 r=list(csv.DictReader((t.path/'predictions.csv').open(encoding='utf-8-sig')))
 assert len(r)==8 and sum(x['prediction_valid']=='1' for x in r)==4
 cap=h.cv2.VideoCapture(str(t.path/'raw_video.mp4'));assert int(cap.get(7))==8;cap.release()
 assert json.loads((t.path/'recording_status.json').read_text())['complete']
 print('PASS',t.path)
