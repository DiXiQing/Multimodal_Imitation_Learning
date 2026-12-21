"""Per size (default 20 mm, --size=30/40): keep the 200 highest-R2 trials of cohort A_New1207, rebuild the reference from those 200, re-score and re-bin.
Calculation only: no trial is moved, deleted or modified. Selection uses the scores in A_New1207/per_trial_r2.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import R2_Consistency_1206Yang as M

N_KEEP = 200
SIZE = int(next((a.split('=')[1] for a in sys.argv if a.startswith('--size=')), 20))
SD = {20: '2', 30: '3', 40: '4'}[SIZE]
ALL = '--all' in sys.argv  # rank all direct trials of 2/ (12-05 + 12-07) instead of only the 12-07 ones
SRC = M.OUT / ('B_AllDirect' if ALL else 'A_New1207') / 'per_trial_r2.csv'
_arg = lambda k: next((a.split('=', 1)[1] for a in sys.argv if a.startswith(f'--{k}=')), None)
if _arg('src'): SRC = Path(_arg('src'))  # e.g. a per-size recompute
EXCLUDE = set(pd.read_csv(_arg('exclude'), encoding='utf-8-sig').folder) if _arg('exclude') else set()  # e.g. broken trials
OUT = M.OUT / ((f'{SIZE}mm_Top200_AllDirect' if ALL else f'A_{SIZE}mm_Top200'))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(SRC, encoding='utf-8-sig')
    excl = a[(a.size_mm == SIZE) & (a.folder.isin(EXCLUDE) | a.r2.isna())]
    g = a[(a.size_mm == SIZE) & a.r2.notna() & ~a.folder.isin(EXCLUDE)].sort_values('r2', ascending=False).reset_index(drop=True)
    keep, drop = g.iloc[:N_KEEP].copy(), g.iloc[N_KEEP:].copy()
    cut = keep.r2.iloc[-1]
    curves = {}
    for f in keep.folder:
        c, _, _ = M.curve(M.DATA / SD / f); curves[f] = c
    ref = np.nanmean(list(curves.values()), axis=0)
    r2n, npts = [], []
    for f in keep.folder:
        c = curves[f]; m = np.isfinite(c) & np.isfinite(ref); npts.append(int(m.sum()))
        ss = np.sum((c[m] - c[m].mean()) ** 2)
        r2n.append(float(1 - np.sum((c[m] - ref[m]) ** 2) / ss) if m.sum() >= M.MIN_PTS and ss > 1e-12 else np.nan)
    keep['r2_original_ref'] = keep.r2; keep['bin_original_ref'] = keep.bin
    keep['r2_top200_ref'] = r2n; keep['n_common_grid_top200'] = npts
    keep['bin_top200_ref'] = [M.bin_of(r) for r in r2n]
    keep['rank_original'] = np.arange(1, len(keep) + 1)
    cols = ['rank_original', 'folder', 'batch', 'r2_original_ref', 'bin_original_ref', 'r2_top200_ref', 'bin_top200_ref', 'n_common_grid_top200', 'seg_status', 'notes']
    keep[cols].to_csv(OUT / 'kept_200.csv', index=False, encoding='utf-8-sig')
    drop = drop.assign(drop_reason='R2 below top 200')
    if len(excl): drop = pd.concat([drop, excl.assign(drop_reason=['cannot compute R2' if pd.isna(r) else 'broken (Review rule)' for r in excl.r2])])
    drop[['folder', 'batch', 'r2', 'bin', 'seg_status', 'drop_reason', 'notes']].to_csv(OUT / f'dropped_{len(drop)}.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'x_L_over_L0': M.GRID, f'ref_{SIZE}mm_top200': ref}).to_csv(OUT / 'reference_curve_top200.csv', index=False, encoding='utf-8-sig')
    rows = []
    for b in M.BINS:
        k1 = int((keep.bin_original_ref == b).sum()); k2 = int((keep.bin_top200_ref == b).sum())
        rows.append(dict(bin=b, original_ref=f'{k1} ({100*k1/len(keep):.1f}%)', top200_ref=f'{k2} ({100*k2/len(keep):.1f}%)', count_original_ref=k1, count_top200_ref=k2))
    bins = pd.DataFrame(rows); bins.to_csv(OUT / 'bin_counts.csv', index=False, encoding='utf-8-sig')
    s = keep.r2_top200_ref.dropna()
    summ = dict(n_pool=len(g), n_kept=len(keep), n_1205_kept=int((keep.batch == '1205_manual').sum()), n_1205_dropped=int((drop.batch == '1205_manual').sum()), cutoff_r2_original=cut, n_review_required_kept=int((keep.seg_status == 'review_required').sum()),
                mean=s.mean(), median=s.median(), min=s.min(), max=s.max(),
                orig_mean=keep.r2_original_ref.mean(), orig_median=keep.r2_original_ref.median(), orig_min=keep.r2_original_ref.min())
    pd.Series(summ).to_csv(OUT / 'summary.csv', header=['value'], encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    for b in M.BINS[:6]:
        gb = keep[keep.bin_top200_ref == b]
        for i, f in enumerate(gb.folder):
            ax.plot(M.GRID, curves[f], color=M.COLORS[b], lw=0.8, alpha=0.55, label=f'{b}: {len(gb)} ({100*len(gb)/len(keep):.1f}%)' if i == 0 else None)
    ax.plot(M.GRID, ref, color='black', lw=2.5, label='mean reference (top 200)')
    ax.set_xlim(1.0, 0.15); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc='upper right')
    ax.set_xlabel('normalized distance L/L0'); ax.set_ylabel('finger aperture (mm)')
    ax.set_title(f'{SIZE} mm, top 200 of {len(g)} trials, re-scored against top-200 reference')
    fig.tight_layout(); fig.savefig(OUT / f'overlay_{SIZE}mm_top200.png'); plt.close(fig)
    print(pd.Series(summ).to_string()); print(bins[['bin', 'original_ref', 'top200_ref']].to_string(index=False))


if __name__ == '__main__':
    main()
