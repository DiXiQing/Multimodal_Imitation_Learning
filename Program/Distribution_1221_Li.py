"""Scatter (duration vs initial distance) + distance-aperture overlay for Data/1221_Li/{2,3,4}.
Read-only on data; same definitions and style as Distribution_1206Yang_20261210.py. review_required is not plotted.

  duration_s          = t_camera[-1] - t_camera[4]
  initial_distance_mm = index_mcp_object_distance_mm at row 4 (not plotted if that row is invalid)
  L0                  = distance at first valid row; overlay = (L/L0, finger_width_mm), invalid rows left as gaps
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data' / '1221_Li'
OUT = ROOT / 'Report' / 'Distribution_1221_Li'
SIZES = {'2': 20, '3': 30, '4': 40}
COLORS = {20: '#E8579A', 30: '#2F6DB5', 40: '#7A7A7A'}
START = 4

plt.rcParams.update({'font.family': 'Arial', 'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 10,
                     'xtick.labelsize': 10, 'ytick.labelsize': 10, 'axes.grid': True, 'grid.color': '#DDDDDD',
                     'grid.linewidth': 0.6, 'axes.edgecolor': '#333333', 'svg.fonttype': 'none'})


def save(fig, ax, name):
    ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0)); ax.set_axisbelow(True); fig.tight_layout()
    for ext in ('png', 'svg'): fig.savefig(OUT / f'{name}.{ext}', dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pts, traj = [], []
    for sd, mm in SIZES.items():
        for p in sorted((DATA / sd).glob('trial_*')):
            df = pd.read_csv(p / 'camera.csv', encoding='utf-8-sig')
            t, L, d = (pd.to_numeric(df[c], errors='coerce').to_numpy(float)
                       for c in ('t_camera', 'index_mcp_object_distance_mm', 'finger_width_mm'))
            ok = (df['valid'] == 1).to_numpy() & (df['index_mcp_distance_valid'] == 1).to_numpy() & np.isfinite(L) & np.isfinite(d)
            if len(df) <= START or not ok.any():
                print('SKIPPED', p); continue
            i0 = int(np.argmax(ok))
            pts.append(dict(size_mm=mm, folder=p.name, duration_s=t[-1] - t[START], initial_distance_mm=L[START],
                            start_row_valid=bool(ok[START]), n_rows=len(df), invalid_rows=int((~ok).sum()), L0_mm=L[i0], L0_row=i0))
            traj.append((mm, np.where(ok, L / L[i0], np.nan), np.where(ok, d, np.nan)))
    pts = pd.DataFrame(pts)
    pts.to_csv(OUT / 'scatter_points.csv', index=False, encoding='utf-8-sig')

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for mm in COLORS:
        g = pts[(pts.size_mm == mm) & pts.start_row_valid]
        ax.scatter(g.duration_s, g.initial_distance_mm, s=26, color=COLORS[mm], alpha=0.75, edgecolors='none', label=f'{mm} mm (n={len(g)})')
    ax.set_xlabel('Trial duration (s)'); ax.set_ylabel('Initial hand-object distance (mm)')
    save(fig, ax, 'scatter_duration_vs_initial_distance')

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for mm, x, y in reversed(traj): ax.plot(x, y, color=COLORS[mm], lw=0.8, alpha=0.45)
    for mm in COLORS: ax.plot([], [], color=COLORS[mm], lw=1.5, label=f'{mm} mm (n={sum(k[0] == mm for k in traj)})')
    ax.set_xlabel('Normalized distance L/L$_0$'); ax.set_ylabel('Grip aperture d (mm)')
    save(fig, ax, 'overlay_distance_aperture')

    print(pts.groupby('size_mm')[['duration_s', 'initial_distance_mm']].describe().round(2).T.to_string())
    print(pts[(~pts.start_row_valid) | (pts.invalid_rows > 0) | (pts.L0_row > 0)].to_string())
    print('max L/L0', max(np.nanmax(x) for _, x, _ in traj), 'aperture range', min(np.nanmin(y) for *_, y in traj), max(np.nanmax(y) for *_, y in traj))


if __name__ == '__main__':
    main()
