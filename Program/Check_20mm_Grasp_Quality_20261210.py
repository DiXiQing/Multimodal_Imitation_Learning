"""Read-only quality features for 20 mm trials (Data/1206Yang/2 direct trials, optionally backup).
Features (raw samples, valid rows only; a 3-sample median is used ONLY for peak detection):
  duration_s      = t_camera[-1] - t_camera[4]
  LL0_max         = max L/L0 (L0 = first valid row, same as R2 analysis)
  max_dL_step_mm  = max |dL| between consecutive valid rows
  n_ap_peaks      = aperture peaks with prominence >= PROM mm before final closure
  near_L0_ap_osc  = aperture reversals (>= OSC mm swing) while L/L0 >= 0.9
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import find_peaks, medfilt
sys.path.insert(0, str(Path(__file__).parent))
import R2_Consistency_1206Yang as M

PROM, OSC = 10.0, 8.0
TH = dict(duration_s=3.0, LL0_max=1.1, max_dL_step_mm=54.0, n_ap_peaks=1, near_L0_ap_osc=1)


def reversals(a, amp):
    """count direction reversals with swing >= amp (zigzag)."""
    if len(a) < 3: return 0
    n, ext, dirn, lo, hi = 0, a[0], 0, a[0], a[0]
    for v in a[1:]:
        if dirn == 0:
            lo, hi = min(lo, v), max(hi, v)
            if v - lo >= amp: dirn, ext = 1, v
            elif hi - v >= amp: dirn, ext = -1, v
        elif dirn == 1:
            if v > ext: ext = v
            elif ext - v >= amp: n += 1; dirn, ext = -1, v
        else:
            if v < ext: ext = v
            elif v - ext >= amp: n += 1; dirn, ext = 1, v
    return n


def features(path):
    df, L, d, ok = M.load(path)
    t = pd.to_numeric(df['t_camera'], errors='coerce').to_numpy(float)
    r = dict(folder=Path(path).name, n_rows=len(df), duration_s=t[-1] - t[4] if len(t) >= 5 else np.nan)
    Lv, dv = L[ok], d[ok]
    L0 = Lv[0]; x = Lv / L0
    r['LL0_max'] = float(x.max()); r['LL0_min'] = float(x.min())
    r['max_dL_step_mm'] = float(np.max(np.abs(np.diff(Lv)))) if len(Lv) > 1 else 0.0
    ds = medfilt(dv, 3) if len(dv) >= 3 else dv
    # final closure = last time aperture is at its global max before the end-of-trial min
    pk, pr = find_peaks(np.r_[-np.inf, ds, -np.inf], prominence=PROM)
    pk = pk - 1
    imin = int(np.argmin(ds[int(np.argmax(ds)):]) + np.argmax(ds))
    r['n_ap_peaks'] = int((pk <= imin).sum())
    r['ap_peak_times_s'] = ';'.join(f'{t[ok][i] - t[ok][0]:.2f}' for i in pk)
    near = x >= 0.9
    r['near_L0_ap_osc'] = reversals(ds[near], OSC) if near.sum() >= 3 else 0
    r['near_L0_ap_range_mm'] = float(np.ptp(dv[near])) if near.any() else 0.0
    r['near_L0_time_s'] = float(t[ok][near][-1] - t[ok][0]) if near.any() else 0.0
    fl = [k for k, v in TH.items() if np.isfinite(r[k]) and r[k] > v]
    r['flags'] = ';'.join(fl)
    return r


def run(dirs):
    rows = []
    for d, where in dirs:
        for p in sorted(d.iterdir()):
            if p.is_dir() and (p / 'camera.csv').exists():
                f = features(p); f['location'] = where; rows.append(f)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    df = run([(M.DATA / '2', 'kept'), (M.DATA / '2' / 'backup', 'backup')])
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(df[df.location == 'kept']['flags'].value_counts().head(20))
