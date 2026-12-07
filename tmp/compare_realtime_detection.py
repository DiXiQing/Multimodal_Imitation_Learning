import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'Program'))
import cv2,numpy as np,mediapipe as mp
import Realtime_Ferina_Three_Models_LinearFit5 as old
import Record_HD_LSTM as new
frame=np.full((260,540,3),220,np.uint8);frame[100:130,200:230]=15
results=[]
for name,module,complexity,confidence in [('realtime',old,1,.5),('HD',new,0,.6)]:
 hands=mp.solutions.hands.Hands(max_num_hands=1,model_complexity=complexity,min_detection_confidence=confidence,min_tracking_confidence=confidence)
 hand=[];obj=[]
 for i in range(15):
  t=time.perf_counter();module.detect_fingers(frame,hands);h=(time.perf_counter()-t)*1000
  t=time.perf_counter();module.detect_cube(frame);o=(time.perf_counter()-t)*1000
  if i>=3:hand.append(h);obj.append(o)
 hands.close();results.append(dict(script=name,hand_ms=float(np.median(hand)),object_ms=float(np.median(obj))))
print(json.dumps(results))
