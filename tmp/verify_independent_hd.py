import sys,time,multiprocessing,csv
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'Program'))
import Record_HD_LSTM as h
import numpy as np
class FakeCamera:
 def __init__(self,*a):pass
 def isOpened(self):return True
 def set(self,*a):pass
 def read(self):
  time.sleep(1/30);return True,np.zeros((720,1280,3),dtype=np.uint8)
 def release(self):pass
def worker(*args):
 h.cv2.VideoCapture=FakeCamera;h.capture_hd(*args)
if __name__=='__main__':
 multiprocessing.freeze_support()
 pixels=multiprocessing.RawArray('B',640*640*3);meta=multiprocessing.Array('d',6,lock=False);lock=multiprocessing.Lock();parent,child=multiprocessing.Pipe()
 p=multiprocessing.Process(target=worker,args=(0,1280,720,30,pixels,meta,lock,child));p.start();child.close()
 deadline=time.time()+15
 while meta[0]==0 and time.time()<deadline:time.sleep(.05)
 assert meta[0]>0
 folder=Path('tmp/hd_independent_test');folder.mkdir(exist_ok=True)
 parent.send(('start',str(folder)));assert parent.poll(15);assert parent.recv()[0]=='ok'
 # Deliberately do no foreground preview/detection for one second.
 time.sleep(1)
 parent.send(('stop',None));assert parent.poll(15);status,n=parent.recv();assert status=='ok' and n>=15,(status,n)
 parent.send(('quit',None));p.join(10);assert p.exitcode==0
 r=list(csv.DictReader((folder/'video_frames.csv').open(encoding='utf-8-sig')));assert len(r)==n
 assert all(float(b['t_camera'])>float(a['t_camera']) for a,b in zip(r,r[1:]))
 cap=h.cv2.VideoCapture(str(folder/'raw_video.mp4'));decoded=0
 while cap.read()[0]:decoded+=1
 cap.release();assert decoded==n
 print('PASS: foreground inactive; HD frames=',n,'preview=',int(meta[2]),int(meta[3]),'CSV/video counts agree')
