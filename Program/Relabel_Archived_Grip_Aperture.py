from pathlib import Path
import xml.etree.ElementTree as ET,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ns={'s':'http://www.w3.org/2000/svg'}
base=Path('Report/Two_Participant_Comparison/Font_Preview');out=base/'Grip_Aperture';out.mkdir(exist_ok=True)
for name in ['1115_Song','1101_D']:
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
 ax.set_xlim((left-origin)/step,(left+width-origin)/step);ax.set_ylim(0,120)
 ax.set_xlabel(r'Normalized distance $L/L_0$',fontsize=16);ax.set_ylabel('Grip aperture d (mm)',fontsize=16);ax.tick_params(labelsize=14);ax.legend(fontsize=14,loc='lower left');ax.grid(alpha=.17);ax.set_axisbelow(True);fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(out/(name+'_grip_aperture.'+ext))
 plt.close(fig);print(name,counts)
