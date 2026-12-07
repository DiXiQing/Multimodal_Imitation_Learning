import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('Data/1101_D')
source = Path('Report/Two_Participant_Comparison/Replacement_3p0s/current600_conditions.csv')
out = Path('Report/Dataset_Three_Examples_Highlighted_FullDuration')
examples = {
    20: ('A', '20261101_195719'),
    30: ('B', '20261103_143927'),
    40: ('C', '20261103_120147'),
}
colors = {20: '#EF737C', 30: '#62ABD4', 40: '#777777'}

with source.open(encoding='utf-8-sig', newline='') as file:
    reader = csv.DictReader(file)
    rows = list(reader)
    fields = reader.fieldnames

for size, (_, trial) in examples.items():
    matches = [row for row in rows if int(row['size_mm']) == size and row['trial'] == trial]
    if len(matches) != 1:
        raise ValueError(f'Expected one point for {size} mm / {trial}, got {len(matches)}')
    camera_path = root / f'{size}mm' / trial / 'camera.csv'
    with camera_path.open(encoding='utf-8-sig', newline='') as file:
        frames = list(csv.DictReader(file))
    duration = float(frames[-1]['t_camera']) - float(frames[0]['t_camera'])
    matches[0]['action_duration_s'] = str(duration)

out.mkdir(parents=True, exist_ok=True)

fig,ax=plt.subplots(figsize=(7.2,4.8),dpi=220)
for size,color in colors.items():
 rr=[r for r in rows if int(r['size_mm'])==size];ax.scatter([float(r['action_duration_s']) for r in rr],[float(r['initial_distance_mm']) for r in rr],s=11,c=color,alpha=.85,label=f'{size} mm (n={len(rr)})')
 label,name=examples[size];r=next(r for r in rr if r['trial']==name);x=float(r['action_duration_s']);y=float(r['initial_distance_mm']);ax.scatter(x,y,s=145,facecolors='none',edgecolors='#E38B26',linewidths=2,zorder=5);ax.annotate(label,(x,y),xytext=(10,12),textcoords='offset points',fontsize=13,fontweight='bold',color='#A95C0B',zorder=6)
ax.set_xlabel('Trial duration (s)',fontsize=16);ax.set_ylabel('Initial hand–object distance (mm)',fontsize=16);ax.tick_params(labelsize=12);ax.grid(alpha=.18);ax.set_axisbelow(True);ax.legend(fontsize=10,loc='lower right');fig.tight_layout()
for ext in ['png','svg']:fig.savefig(out/f'scatter_examples_ABC.{ext}')
plt.close(fig)

with (out / 'current600_conditions_ABC_full_duration.csv').open(
    'w', encoding='utf-8-sig', newline=''
) as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
