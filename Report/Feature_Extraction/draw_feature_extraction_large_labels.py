from pathlib import Path
import ast,csv,json
import cv2,numpy as np,mediapipe as mp
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[2]
folder=root/'Data/1101_D/20mm/20261101_195810'
out=root/'Report/Feature_Extraction'
original=cv2.imread(str(folder/'frames/frame_005517.jpg'))
crop=cv2.imread(str(folder/'frames/frame_005517(1).jpg'))
score=cv2.matchTemplate(original,crop,cv2.TM_CCOEFF_NORMED)
_,quality,_,offset=cv2.minMaxLoc(score)
print('crop',offset,'match',quality)
if quality<.85:raise ValueError('Could not align supplied crop')
with (folder/'camera.csv').open(encoding='utf-8-sig') as f:
 row=next(r for r in csv.DictReader(f) if r['frame']=='5517')
settings=json.loads((folder/'settings.json').read_text(encoding='utf-8-sig'))
with mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=1,min_detection_confidence=.4) as hands:
 result=hands.process(cv2.cvtColor(original,cv2.COLOR_BGR2RGB))
 if not result.multi_hand_landmarks:raise ValueError('Hand not detected')
 marks=result.multi_hand_landmarks[0]
 coords=np.array([[m.x*original.shape[1],m.y*original.shape[0]] for m in marks.landmark])
for idx,prefix in [(0,'wrist'),(4,'thumb'),(5,'index_mcp'),(8,'index')]:
 coords[idx]=[float(row[prefix+'_x']),float(row[prefix+'_y'])]
# Reuse the recording script's exact colour and contour detector.
tree=ast.parse((root/'Program/Record.py').read_text(encoding='utf-8-sig'))
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['color_ranges','detect_cube']]
namespace={'cv2':cv2,'np':np}
exec(compile(ast.Module(body=functions,type_ignores=[]),'Record detector','exec'),namespace)
(_,box),_=namespace['detect_cube'](original,black_max=settings['v'],saturation_max=settings['s'],min_area=settings['area'],color='black',max_area=settings['max_area'])
if box is None:raise ValueError('Object not detected')
factor=5
image=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)).resize((crop.shape[1]*factor,crop.shape[0]*factor),Image.Resampling.LANCZOS)
d=ImageDraw.Draw(image)
def xy(point):
 return tuple((np.asarray(point)-offset)*factor)
def line(a,b,color,width=3):
 d.line([xy(a),xy(b)],fill=color,width=width)
def dot(p,r,color):
 x,y=xy(p);d.ellipse((x-r,y-r,x+r,y+r),fill=color)
for a,b in mp.solutions.hands.HAND_CONNECTIONS:line(coords[a],coords[b],'#ABB7B1',1)
for i,p in enumerate(coords):
 dot(p,3,'#91BBA1')
x,y,w,h=box
d.rectangle([xy((x,y)),xy((x+w,y+h))],outline='#57E363',width=3)
obj=np.array([float(row['object_x']),float(row['object_y'])])
line(obj,coords[5],'#F8A239',9)
line(coords[4],coords[8],'#42C9F5',9)
dot(obj,6,'#FF665C')
dot(coords[5],7,'#F8A239')
dot(coords[4],6,'#42C9F5');dot(coords[8],6,'#42C9F5')
font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',52)
def label(text,point,offset):
 x,y=xy(point);x+=offset[0];y+=offset[1]
 box=d.textbbox((x,y),text,font=font,anchor='mm')
 d.rounded_rectangle((box[0]-9,box[1]-5,box[2]+9,box[3]+5),radius=6,fill='white')
 d.text((x,y),text,font=font,anchor='mm',fill='#163345')
label('L',(obj+coords[5])/2,(0,-42))
label('d',(coords[4]+coords[8])/2,(34,10))
image.save(out/'feature_extraction_overlay_large_labels.png')
print(out/'feature_extraction_overlay_large_labels.png')
