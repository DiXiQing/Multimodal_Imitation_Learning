from pathlib import Path
import xml.etree.ElementTree as ET,re
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ns={'s':'http://www.w3.org/2000/svg'}
base=Path('Report/Two_Participant_Comparison/Font_Preview');out=Path('Report/Animations/Three_Trial_Restored30_143927_20261129');out.mkdir(exist_ok=True)
for name in ['1101_D']:
 source=base/(name+'_overlay_16_14_ratio6_5.svg');root=ET.parse(source).getroot()
 ticks=[]
 for g in root.findall('.//s:g',ns):
  if re.fullmatch('xtick_[0-9]+',g.get('id','')):
   path=g.find('.//s:path',ns);ticks.append(float(re.findall(r'[-+]?\d*\.?\d+',path.get('d'))[0]))
 # Tick values are 0.2, 0.4, ..., 1.0 in both original figures.
 step=(ticks[1]-ticks[0])/.2;origin=ticks[0]-.2*step
 clip=root.find('.//s:clipPath/s:rect',ns);left=float(clip.get('x'));top=float(clip.get('y'));width=float(clip.get('width'));height=float(clip.get('height'));bottom=top+height
 fig,ax=plt.subplots(figsize=(7.2,6),dpi=240);counts={}
 for g in root.findall('.//s:g',ns):
  if not re.fullmatch('line2d_[0-9]+',g.get('id','')):continue
  p=g.find('s:path',ns)
  if p is None or p.get('clip-path') is None:continue
  style=p.get('style','')
  if 'stroke-opacity' not in style or 'stroke: #b0b0b0' in style:continue
  color=re.search(r'stroke: (#[0-9a-fA-F]+)',style).group(1)
  opacity=float(re.search(r'stroke-opacity: ([\d.]+)',style).group(1));lw=float(re.search(r'stroke-width: ([\d.]+)',style).group(1))
  # Plot path consists of M/L samples only, directly preserving the archived curves.
  commands=re.findall(r'([ML])\s*([-+\d.eE]+)\s+([-+\d.eE]+)',p.get('d'))
  xs=[];ys=[]
  for cmd,x,y in commands:
   if cmd=='M' and xs:xs.append(np.nan);ys.append(np.nan)
   xs.append((float(x)-origin)/step);ys.append((bottom-float(y))/height*120)
  ax.plot(xs,ys,color=color,alpha=opacity,lw=lw);counts[color]=counts.get(color,0)+1
 for color,label in zip(counts,['20 mm','30 mm','40 mm']):ax.plot([],[],color=color,lw=1.5,label=f'{label} (n={counts[color]})')
 import csv
 examples={20:('A','20261101_195719'),30:('B','20261103_143927'),40:('C','20261103_120147')}
 for size,(label,trial) in examples.items():
  rows=list(csv.DictReader((Path('Data/1101_D')/f'{size}mm'/trial/'camera.csv').open(encoding='utf-8-sig')))
  distance=np.array([float(r['index_mcp_object_distance_mm']) for r in rows])
  aperture=np.array([float(r['finger_width_mm']) for r in rows])
  t=np.array([float(r['t_camera']) for r in rows]);t-=t[0]
  initial_distance=distance[0]
  window=min(11,len(t) if len(t)%2 else len(t)-1)
  display_times=np.r_[np.arange(0,t[-1],1/60),t[-1]]
  def smooth(values):
   filtered=savgol_filter(values,window,3) if window>=5 else values.copy()
   filtered+=np.interp(t,t[[0,-1]],(values-filtered)[[0,-1]])
   return np.maximum(0,PchipInterpolator(t,filtered)(display_times))
  distance=smooth(distance);aperture=smooth(aperture)
  normalized=distance/initial_distance
  color={20:'#E94F64',30:'#228FCC',40:'#333333'}[size]
  ax.plot(normalized,aperture,color='white',lw=4.5,zorder=4)
  ax.plot(normalized,aperture,color=color,lw=2.6,zorder=5)
  i=int(np.nanargmax(aperture))
  ax.annotate(label,(normalized[i],aperture[i]),xytext=(5,{20:-23,30:10,40:10}[size]),textcoords='offset points',fontsize=15,fontweight='bold',color=color,zorder=6,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
 ax.set_xlim((left-origin)/step,(left+width-origin)/step);ax.set_ylim(0,120)
 ax.set_xlabel(r'Normalized distance $L/L_0$',fontsize=16);ax.set_ylabel('Grip aperture d (mm)',fontsize=16);ax.tick_params(labelsize=14);ax.legend(fontsize=14,loc='lower left');ax.grid(alpha=.17);ax.set_axisbelow(True);fig.tight_layout()
 for ext in ['png','svg','pdf']:fig.savefig(out/('distance_aperture_overlay.'+ext))
 plt.close(fig);print(name,counts)
