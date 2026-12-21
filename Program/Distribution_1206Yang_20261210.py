"""Duration vs initial hand-object distance scatter + distance-aperture overlay for Data/1206Yang/{2,3,4}.
Read-only on data. Only folders directly under each size dir; backup/review_required/report dirs excluded.

Definitions
  duration_s           = t_camera[-1] - t_camera[4]  (5th sampled row to last row); trials with < 5 rows excluded
  initial_distance_mm  = index_mcp_object_distance_mm at row index 4; flagged (not substituted) if that row is invalid
  L0                   = taken from Report/R2_Consistency_1206Yang/B_AllDirect/per_trial_r2.csv (L0_mm, first valid row);
                         if a trial is missing there, first valid row is used and noted
  overlay              = (L/L0, finger_width_mm) in original time order; rows with valid!=1, index_mcp_distance_valid!=1
                         or non-finite values are left as gaps (no interpolation, no smoothing)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data' / '1206Yang'
OUT = ROOT / 'Report' / (sys.argv[1] if len(sys.argv) > 1 else 'Distribution_1206Yang_20261210')
R2CSV = ROOT / 'Report' / 'R2_Consistency_1206Yang' / 'B_AllDirect' / 'per_trial_r2.csv'
SIZES = {'2': 20, '3': 30, '4': 40}
COLORS = {20: '#E8579A', 30: '#2F6DB5', 40: '#7A7A7A'}
EXCL = ('backup', 'review', 'report')
START = 4

plt.rcParams.update({'font.family': 'Arial', 'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 12, 'legend.fontsize': 10,
                     'xtick.labelsize': 10, 'ytick.labelsize': 10, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'axes.grid': True, 'grid.color': '#DDDDDD', 'grid.linewidth': 0.6, 'axes.edgecolor': '#333333', 'svg.fonttype': 'none'})


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    l0tab = pd.read_csv(R2CSV, encoding='utf-8-sig').set_index(['size_mm', 'folder'])
    inc, pts, traj = [], [], {}
    for sd, mm in SIZES.items():
        for p in sorted((DATA / sd).iterdir()):
            r = dict(size_mm=mm, folder=p.name, included=False, reason='', notes='')
            if not p.is_dir(): r['reason'] = 'not a directory'; inc.append(r); continue
            if any(k in p.name.lower() for k in EXCL): r['reason'] = 'backup/review/report directory (not read)'; inc.append(r); continue
            if not (p / 'camera.csv').exists() or not (p / 'segment.json').exists():
                r['reason'] = 'no camera.csv/segment.json (not a segmented trial)'; inc.append(r); continue
            j = json.loads((p / 'segment.json').read_text(encoding='utf-8'))
            r['batch'] = '1207 auto segment' if p.name.startswith('trial_') else '1205 manual crop'
            r['seg_status'] = j.get('status', '')
            df = pd.read_csv(p / 'camera.csv', encoding='utf-8-sig')
            if len(df) < START + 1: r['reason'] = f'only {len(df)} rows (< 5)'; inc.append(r); continue
            t = pd.to_numeric(df['t_camera'], errors='coerce').to_numpy(float)
            L = pd.to_numeric(df['index_mcp_object_distance_mm'], errors='coerce').to_numpy(float)
            d = pd.to_numeric(df['finger_width_mm'], errors='coerce').to_numpy(float)
            ok = (df['valid'] == 1).to_numpy() & (df['index_mcp_distance_valid'] == 1).to_numpy() & np.isfinite(L) & np.isfinite(d)
            notes = []
            start_ok = bool(ok[START])
            if not start_ok: notes.append('row 4 (5th frame) invalid: initial distance flagged, not substituted')
            dur = float(t[-1] - t[START])
            # L0 from R2 records
            if (mm, p.name) in l0tab.index and np.isfinite(l0tab.loc[(mm, p.name), 'L0_mm']):
                L0 = float(l0tab.loc[(mm, p.name), 'L0_mm']); L0row = int(l0tab.loc[(mm, p.name), 'L0_row']); L0src = 'R2 record'
            elif ok.any():
                L0row = int(np.argmax(ok)); L0 = float(L[L0row]); L0src = 'first valid row (no R2 record)'
                notes.append('L0 not in R2 record; first valid row used')
            else:
                L0, L0row, L0src = np.nan, -1, 'none'; notes.append('no valid row: no L0, no overlay curve')
            if np.isfinite(L0) and L0row != 0: notes.append(f'L0 from row {L0row}')
            r.update(included=True, notes='; '.join(notes))
            inc.append(r)
            pts.append(dict(folder=p.name, size_mm=mm, batch=r['batch'], duration_s=dur,
                            initial_distance_mm=float(L[START]) if start_ok else np.nan, initial_distance_raw_mm=float(L[START]),
                            start_row_index=START, start_frame=int(df['frame'].iloc[START]), start_row_valid=start_ok,
                            n_rows=len(df), L0_mm=L0, L0_row=L0row, L0_source=L0src, notes=r['notes']))
            if np.isfinite(L0):
                x = np.where(ok, L / L0, np.nan); y = np.where(ok, d, np.nan)
                traj[(mm, p.name)] = (x, y)
    inc = pd.DataFrame(inc); pts = pd.DataFrame(pts)
    inc.to_csv(OUT / 'inclusion_exclusion_list.csv', index=False, encoding='utf-8-sig')
    pts.to_csv(OUT / 'scatter_points.csv', index=False, encoding='utf-8-sig')

    # scatter
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for mm in (20, 30, 40):
        g = pts[(pts.size_mm == mm) & pts.start_row_valid]
        ax.scatter(g.duration_s, g.initial_distance_mm, s=14, color=COLORS[mm], alpha=0.75, edgecolors='none', label=f'{mm} mm (n={len(g)})')
    ax.set_xlabel('Trial duration (s)'); ax.set_ylabel('Initial hand-object distance (mm)')
    ax.legend(frameon=True, framealpha=0.9, edgecolor='#CCCCCC'); ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ('png', 'svg'): fig.savefig(OUT / f'scatter_duration_vs_initial_distance.{ext}', dpi=300)
    plt.close(fig)

    # overlay
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for mm in (40, 30, 20):
        keys = [k for k in traj if k[0] == mm]
        for i, k in enumerate(keys):
            x, y = traj[k]
            ax.plot(x, y, color=COLORS[mm], lw=0.5, alpha=0.25, label=None)
        ax.plot([], [], color=COLORS[mm], lw=1.5, label=f'{mm} mm (n={len(keys)})')
    h, l = ax.get_legend_handles_labels(); order = [l.index(f) for f in sorted(l)]
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=True, framealpha=0.9, edgecolor='#CCCCCC')
    ax.set_xlabel('Normalized distance L/L$_0$'); ax.set_ylabel('Grip aperture d (mm)'); ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ('png', 'svg'): fig.savefig(OUT / f'overlay_distance_aperture.{ext}', dpi=300)
    plt.close(fig)

    print(inc.groupby(['size_mm', 'included', 'reason'], dropna=False).size())
    print(pts.groupby(['size_mm', 'batch']).size())
    print(pts.groupby('size_mm')[['duration_s', 'initial_distance_mm']].describe().round(2).T)
    print('row4 invalid:', (~pts.start_row_valid).sum(), 'L0 src:', pts.L0_source.value_counts().to_dict(), 'L0row!=0:', (pts.L0_row != 0).sum())
    print(pts[pts.notes != ''][['folder', 'size_mm', 'notes']].to_string())


if __name__ == '__main__':
    main()
