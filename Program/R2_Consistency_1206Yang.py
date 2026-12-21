"""Curve-consistency R2 for Data/1206Yang (20/30/40 mm). Read-only on data.

Consistency R2 of each trial's distance-aperture curve against the mean curve of all included
trials of the same size. NOT a model-prediction R2 and NOT a standalone validity criterion.

Method (fixed; do not change silently):
  L = index_mcp_object_distance_mm, d = finger_width_mm (camera.csv)
  valid rows: valid==1 & index_mcp_distance_valid==1 & finite L, d
  x = L / L0, L0 = first valid row's distance (row/frame used is recorded)
  sort by x, average d over identical x
  interpolate onto 300 uniform points in [0.15, 1.00], NaN outside the curve's own x range
  reference = nanmean over all included trials of the size (trial itself included)
  R2 = 1 - sum((d_t - d_ref)^2) / sum((d_t - mean(d_t))^2) on common finite grid points
  >= 30 common points required; zero variance -> cannot compute
Bins: >=0.9, [0.8,0.9), [0.7,0.8), [0.6,0.7), [0,0.6), <0, cannot compute.

Two cohorts are written (each with its own reference curves):
  A_New1207  : only the new 1207 auto-segmented trials (trial_*) directly under each size dir
  B_AllDirect: every segmented trial folder directly under each size dir (1205 manual crops + 1207)
"""
import json, os, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data' / '1206Yang'
OUT = ROOT / 'Report' / 'R2_Consistency_1206Yang'
SIZES = {'2': 20, '3': 30, '4': 40}
GRID = np.linspace(0.15, 1.0, 300)
MIN_PTS = 30
EXCLUDE_DIRS = {'backup', 'review_required', 'report', 'reports', 'recording_reports'}
BINS = ['R2>=0.9', '0.8<=R2<0.9', '0.7<=R2<0.8', '0.6<=R2<0.7', '0<=R2<0.6', 'R2<0', 'cannot compute']
COLORS = {'R2>=0.9': '#1a9850', '0.8<=R2<0.9': '#66bd63', '0.7<=R2<0.8': '#a6d96a',
          '0.6<=R2<0.7': '#fdae61', '0<=R2<0.6': '#f46d43', 'R2<0': '#a50026'}


def bin_of(r):
    if r is None or not np.isfinite(r): return 'cannot compute'
    for lo, name in [(0.9, BINS[0]), (0.8, BINS[1]), (0.7, BINS[2]), (0.6, BINS[3]), (0.0, BINS[4])]:
        if r >= lo: return name
    return BINS[5]


def scan():
    """List direct children of each size dir with inclusion decision (before duplicate check)."""
    rows = []
    for sd, mm in SIZES.items():
        for p in sorted((DATA / sd).iterdir()):
            r = dict(size_mm=mm, folder=p.name, path=str(p), included=False, reason='')
            if not p.is_dir():
                r['reason'] = 'not a directory'; rows.append(r); continue
            low = p.name.lower()
            if low in EXCLUDE_DIRS or 'backup' in low or 'report' in low or 'review' in low:
                r['reason'] = 'backup/review/report directory'; rows.append(r); continue
            if not (p / 'camera.csv').exists() or not (p / 'segment.json').exists():
                r['reason'] = 'no camera.csv/segment.json (not a segmented trial)'; rows.append(r); continue
            j = json.loads((p / 'segment.json').read_text(encoding='utf-8'))
            r['batch'] = '1207_auto' if p.name.startswith('trial_') else '1205_manual'
            r['seg_status'] = j.get('status', '')
            r['seg_flags'] = ' | '.join(j.get('review_flags', []))
            src = j.get('recording_source') or j.get('source', {}).get('path', '')
            r['recording'] = os.path.basename(src)
            r['included'] = True
            rows.append(r)
    return rows


def load(path):
    df = pd.read_csv(Path(path) / 'camera.csv', encoding='utf-8-sig')
    L = pd.to_numeric(df['index_mcp_object_distance_mm'], errors='coerce').to_numpy(float)
    d = pd.to_numeric(df['finger_width_mm'], errors='coerce').to_numpy(float)
    ok = (df['valid'] == 1).to_numpy() & (df['index_mcp_distance_valid'] == 1).to_numpy() & np.isfinite(L) & np.isfinite(d)
    return df, L, d, ok


def mark_duplicates(rows):
    """Same recording + overlapping t_camera interval -> later folder flagged duplicate."""
    inc = [r for r in rows if r['included']]
    for r in inc:
        t = pd.read_csv(Path(r['path']) / 'camera.csv', usecols=['t_camera'], encoding='utf-8-sig')['t_camera']
        r['_t'] = (float(t.min()), float(t.max()))
    for sz in SIZES.values():
        g = sorted([r for r in inc if r['size_mm'] == sz], key=lambda r: (r['recording'], r['_t']))
        kept = []
        for r in g:
            dup = next((k for k in kept if k['recording'] == r['recording'] and r['_t'][0] <= k['_t'][1] and k['_t'][0] <= r['_t'][1]), None)
            if dup is not None:
                ov = min(r['_t'][1], dup['_t'][1]) - max(r['_t'][0], dup['_t'][0])
                r['included'] = False
                r['reason'] = f"duplicate: same recording and overlapping time ({ov:.2f}s) with {dup['folder']}"
            else:
                kept.append(r)
    for r in rows: r.pop('_t', None)


def curve(path):
    df, L, d, ok = load(path)
    info = dict(n_rows=len(df), n_valid_rows=int(ok.sum()), first_row_valid=bool(ok[0]) if len(ok) else False)
    if ok.sum() < 2:
        return None, info, 'fewer than 2 valid rows'
    i0 = int(np.argmax(ok)); L0 = L[i0]
    info.update(L0_row=i0, L0_frame=int(df['frame'].iloc[i0]), L0_mm=float(L0))
    if not (L0 > 0):
        return None, info, 'L0 <= 0'
    x, a = L[ok] / L0, d[ok]
    o = np.argsort(x, kind='stable'); x, a = x[o], a[o]
    u, inv = np.unique(x, return_inverse=True)
    v = np.bincount(inv, weights=a) / np.bincount(inv)
    if len(u) < 2:
        return None, info, 'fewer than 2 distinct x'
    c = np.interp(GRID, u, v, left=np.nan, right=np.nan)
    # diagnostics
    Lv, dv = L[ok], d[ok]
    info.update(x_min=float(u[0]), x_max=float(u[-1]), aperture_ptp_mm=float(np.ptp(dv)),
                aperture_max_mm=float(dv.max()), max_abs_dL_step_mm=float(np.max(np.abs(np.diff(Lv)))) if len(Lv) > 1 else 0.0,
                n_grid_curve=int(np.isfinite(c).sum()))
    return c, info, ''


def notes_for(r):
    n = []
    if r.get('L0_row', 0) != 0 and 'L0_row' in r: n.append(f"first row invalid; L0 from row {r['L0_row']} (frame {r['L0_frame']})")
    if r.get('n_rows') and r['n_rows'] - r.get('n_valid_rows', 0) > 0: n.append(f"{r['n_rows'] - r['n_valid_rows']} invalid rows dropped")
    if r.get('aperture_ptp_mm', 99) < 10: n.append(f"near-constant aperture (range {r['aperture_ptp_mm']:.1f} mm)")
    if r.get('x_min', 0) > 0.5: n.append(f"incomplete approach: min L/L0={r['x_min']:.2f}")
    if r.get('x_max', 1) > 1.15: n.append(f"distance rises above start: max L/L0={r['x_max']:.2f}")
    if r.get('max_abs_dL_step_mm', 0) > 54: n.append(f"distance jump {r['max_abs_dL_step_mm']:.0f} mm between valid rows")
    if r.get('seg_status') == 'review_required': n.append('segment.json status=review_required (folder is directly under size dir)')
    if r.get('seg_flags'): n.append('seg flags: ' + r['seg_flags'])
    return '; '.join(n)


def run(cohort, rows, outdir):
    outdir.mkdir(parents=True, exist_ok=False)
    trials = []
    for r in rows:
        if not r['included']: continue
        if cohort == 'A_New1207' and r['batch'] != '1207_auto': continue
        trials.append(dict(r))
    curves = {}
    for t in trials:
        c, info, err = curve(t['path']); t.update(info); t['error'] = err
        if c is not None: curves[t['folder'] + '@' + str(t['size_mm'])] = c
    refs = {}
    for sz in SIZES.values():
        cs = [curves[k] for k in curves if k.endswith('@' + str(sz))]
        with np.errstate(all='ignore'):
            refs[sz] = np.nanmean(cs, axis=0) if cs else np.full(len(GRID), np.nan)
    for t in trials:
        k = t['folder'] + '@' + str(t['size_mm']); t['r2'] = np.nan; t['n_common_grid'] = 0
        if k in curves:
            c, ref = curves[k], refs[t['size_mm']]
            m = np.isfinite(c) & np.isfinite(ref); t['n_common_grid'] = int(m.sum())
            if m.sum() < MIN_PTS:
                t['error'] = f'only {m.sum()} common grid points (<{MIN_PTS})'
            else:
                ss_tot = np.sum((c[m] - c[m].mean()) ** 2)
                if ss_tot <= 1e-12: t['error'] = 'zero variance of trial curve on common grid'
                else: t['r2'] = float(1 - np.sum((c[m] - ref[m]) ** 2) / ss_tot)
        t['bin'] = bin_of(t['r2']); t['notes'] = notes_for(t)
    df = pd.DataFrame(trials)
    cols = ['folder', 'size_mm', 'batch', 'r2', 'bin', 'n_common_grid', 'error', 'L0_row', 'L0_frame', 'L0_mm', 'first_row_valid',
            'n_rows', 'n_valid_rows', 'x_min', 'x_max', 'aperture_ptp_mm', 'aperture_max_mm', 'max_abs_dL_step_mm', 'seg_status', 'recording', 'notes']
    df = df[[c for c in cols if c in df.columns]].sort_values(['size_mm', 'folder'])
    df.to_csv(outdir / 'per_trial_r2.csv', index=False, encoding='utf-8-sig')
    # summary + bins
    summ, bins = [], []
    for sz in SIZES.values():
        g = df[df.size_mm == sz]; s = g.r2.dropna()
        summ.append(dict(size_mm=sz, n_trials=len(g), n_scored=len(s), mean=s.mean() if len(s) else np.nan, median=s.median() if len(s) else np.nan,
                         min=s.min() if len(s) else np.nan, max=s.max() if len(s) else np.nan))
        for b in BINS:
            k = int((g.bin == b).sum()); pct = 100 * k / len(g) if len(g) else np.nan; bins.append(dict(size_mm=sz, bin=b, count=k, percent=pct, count_percent=f'{k} ({pct:.1f}%)' if len(g) else '—'))
    summ = pd.DataFrame(summ); bins = pd.DataFrame(bins)
    summ.to_csv(outdir / 'summary_by_size.csv', index=False, encoding='utf-8-sig')
    bins.to_csv(outdir / 'bin_counts.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'x_L_over_L0': GRID, **{f'ref_{sz}mm': refs[sz] for sz in SIZES.values()},
                  **{f'n_curves_{sz}mm': np.sum([np.isfinite(curves[k]) for k in curves if k.endswith('@' + str(sz))], axis=0) if any(k.endswith('@' + str(sz)) for k in curves) else 0 for sz in SIZES.values()}}
                 ).to_csv(outdir / 'reference_curves.csv', index=False, encoding='utf-8-sig')
    # top / bottom
    tb = []
    for sz in SIZES.values():
        g = df[(df.size_mm == sz) & df.r2.notna()]
        for lab, h in [('top10', g.nlargest(10, 'r2')), ('bottom10', g.nsmallest(10, 'r2'))]:
            for rank, (_, r) in enumerate(h.iterrows(), 1):
                tb.append(dict(size_mm=sz, list=lab, rank=rank, folder=r.folder, batch=r.batch, r2=r.r2, n_common_grid=r.n_common_grid, notes=r.notes))
    tb = pd.DataFrame(tb); tb.to_csv(outdir / 'top10_bottom10.csv', index=False, encoding='utf-8-sig')
    # plots
    for sz in SIZES.values():
        g = df[df.size_mm == sz]
        fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
        if len(g) == 0:
            ax.text(0.5, 0.5, f'No included trials for {sz} mm in this cohort', ha='center', va='center', transform=ax.transAxes)
        for b in BINS[:6]:  # draw good bins first, worst on top
            gb = g[g.bin == b]
            for i, (_, r) in enumerate(gb.iterrows()):
                ax.plot(GRID, curves[r.folder + '@' + str(sz)], color=COLORS[b], lw=0.8, alpha=0.55, label=f'{b}: {len(gb)} ({100*len(gb)/len(g):.1f}%)' if i == 0 else None)
        if np.isfinite(refs[sz]).any(): ax.plot(GRID, refs[sz], color='black', lw=2.5, label='mean reference')
        nc = int((g.bin == 'cannot compute').sum())
        ax.set_xlim(1.0, 0.15); ax.set_xlabel('normalized distance L/L0 (index MCP to object; approach runs left to right)')
        ax.set_ylabel('finger aperture (mm)'); ax.grid(alpha=0.25)
        ax.set_title(f'{sz} mm, {cohort}: {len(g)} trials, colored by consistency R2 bin' + (f' ({nc} cannot compute, not drawn)' if nc else ''))
        ax.legend(fontsize=8, loc='upper right'); fig.tight_layout()
        fig.savefig(outdir / f'overlay_{sz}mm.png'); plt.close(fig)
    return df, summ, bins, tb


def main():
    if OUT.exists(): shutil.rmtree(OUT)  # own generated outputs only
    OUT.mkdir(parents=True)
    rows = scan(); mark_duplicates(rows)
    inc = pd.DataFrame(rows).drop(columns=['path'])
    inc.to_csv(OUT / 'inclusion_list.csv', index=False, encoding='utf-8-sig')
    res = {}
    for cohort in ['A_New1207', 'B_AllDirect']:
        res[cohort] = run(cohort, rows, OUT / cohort)
    json.dump(dict(grid=[0.15, 1.0, 300], min_common_points=MIN_PTS, distance='index_mcp_object_distance_mm', aperture='finger_width_mm',
                   valid_rows='valid==1 & index_mcp_distance_valid==1 & finite', L0='first valid row (row/frame recorded)', bins=BINS,
                   reference='nanmean of all included trials of same size, per cohort; trial itself included', data_root=str(DATA)),
              open(OUT / 'method.json', 'w', encoding='utf-8'), indent=2)
    for c, (df, summ, bins, tb) in res.items():
        print('=====', c); print(summ.to_string(index=False))
        print(bins.pivot(index='bin', columns='size_mm', values='count').reindex(BINS).to_string())


if __name__ == '__main__':
    main()
