"""Consistency R2 for Data/1221_Li after adding the 2026-12-24 trials (20/30/40 mm). Same method as R2_Consistency_1206Yang.py
(functions imported, main() not called). Read-only on data; review_required trials excluded.
Also adds r2_loo: reference curve = mean of the other trials of the same size (trial itself excluded)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import R2_Consistency_1206Yang as M
M.DATA = M.ROOT / 'Data' / '1221_Li'
OUT = M.ROOT / 'Report' / (sys.argv[1] if len(sys.argv) > 1 else 'R2_Consistency_1221Li_with1224')
rows = M.scan(); M.mark_duplicates(rows)
for r in rows:
    if r['included']: r['batch'] = '1221_auto'
df, summ, bins, tb = M.run('1221_Li', rows, OUT)  # fails if OUT already exists
pd.DataFrame(rows).drop(columns=['path']).to_csv(OUT / 'inclusion_list.csv', index=False, encoding='utf-8-sig')
df['r2_loo'] = np.nan
for sd, mm in M.SIZES.items():
    g = df[df.size_mm == mm]
    C = {i: M.curve(M.DATA / sd / f)[0] for i, f in g.folder.items()}
    C = {i: c for i, c in C.items() if c is not None}
    for i, c in C.items():
        with np.errstate(all='ignore'): ref = np.nanmean([v for j, v in C.items() if j != i], axis=0)
        m = np.isfinite(c) & np.isfinite(ref)
        if m.sum() >= M.MIN_PTS:
            df.loc[i, 'r2_loo'] = 1 - np.sum((c[m] - ref[m])**2) / np.sum((c[m] - c[m].mean())**2)
df.to_csv(OUT / 'per_trial_r2.csv', index=False, encoding='utf-8-sig')
g = df.groupby('size_mm').r2_loo
summ = summ.merge(pd.DataFrame(dict(loo_mean=g.mean(), loo_median=g.median())).reset_index(), on='size_mm')
summ.to_csv(OUT / 'summary_by_size.csv', index=False, encoding='utf-8-sig')
print(summ.round(3).to_string(index=False))
print('ALL', df[['r2', 'r2_loo']].agg(['count', 'mean', 'median']).round(3).to_string())
print(bins.pivot(index='bin', columns='size_mm', values='count_percent').reindex(M.BINS).to_string())
print('excluded:', pd.Series([r['reason'] for r in rows if not r['included']]).value_counts().to_string())
print(df[(df.r2 < 0.6) | df.r2.isna()][['folder', 'size_mm', 'r2', 'r2_loo', 'n_common_grid', 'x_min', 'error', 'notes']].to_string(index=False))

df['day'] = df.folder.str.extract(r'trial_(\d{8})')[0]
print(df.groupby(['size_mm', 'day'])[['r2', 'r2_loo']].agg(['count', 'mean', 'median', 'min']).round(3).to_string())
print(df.groupby('size_mm').r2_loo.describe(percentiles=[.05, .1, .25, .5]).round(3).to_string())
