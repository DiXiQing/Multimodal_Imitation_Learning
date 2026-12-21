"""Recompute consistency R2 bins for 40 mm only (all trials directly under Data/1206Yang/4).
Same method as R2_Consistency_1206Yang.py (imports its functions), but does NOT call its main(),
which would delete the whole Report/R2_Consistency_1206Yang folder (20/30 mm move logs live there)."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import R2_Consistency_1206Yang as M
M.SIZES = {'4': 40}
out = M.OUT / (sys.argv[1] if len(sys.argv) > 1 else '40mm_Recompute_20261210')
rows = M.scan(); M.mark_duplicates(rows)
pd.DataFrame(rows).drop(columns=['path']).to_csv(out.parent / (out.name + '_inclusion.csv'), index=False, encoding='utf-8-sig')
df, summ, bins, tb = M.run('B_AllDirect', rows, out)
print(summ.to_string(index=False)); print(bins[['bin', 'count_percent']].to_string(index=False))
old = pd.read_csv(M.OUT / 'B_AllDirect' / 'per_trial_r2.csv', encoding='utf-8-sig'); old = old[old.size_mm == 40].set_index('folder').r2
new = df.set_index('folder').r2
print('max |new-old| R2:', (new - old.reindex(new.index)).abs().max(), 'n old', len(old), 'n new', len(new))
print(df[df.r2.isna()][['folder', 'error', 'n_rows']].to_string(index=False))
print(df.groupby('batch').r2.describe().round(3).to_string())
