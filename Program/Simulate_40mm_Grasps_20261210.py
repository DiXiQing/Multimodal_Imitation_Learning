"""SIMULATED 40 mm grasp trials, generated from the real trials directly under Data/1206Yang/4.

Output: Data/Simulated_40mm_20261210/trial_YYYYMMDD_HHMMSS_FFFFFF x 20 (synthetic, NOT experimental data).
Folder names follow the real trial format: date/time of the (synthetic) first t_camera in JST + its source frame number,
with the 20 trials laid out as one simulated continuous recording (real-like idle intervals, ~30 fps frame numbering);
the parent folder name, settings.json "SIMULATED": true and the README mark them as simulated.
Real data are only read, never written.

Method
1. Real analysis (200 real trials in Data/1206Yang/4, backup excluded):
   - distance model per trial, x = L/L0:  x(t) = 1 - (1 - x_end) * mj(((t - t_s) / D) ** p)
   - aperture model per trial: rest a_r -> min-jerk rise (r1) -> peak a_p held dw -> min-jerk fall (f1) -> hold a_h
     (mj = minimum-jerk 10u^3 - 15u^4 + 6u^5; rise/fall/dwell describe the opening-closing rhythm and peak shape)
   - fitted by least squares on the raw samples; residuals -> AR(1) fluctuation model (std, lag-1 coefficient),
     separately for the static phases (rest/hold) and the movement phase
   - hand geometry in a hand frame aligned with the object->index-MCP direction (fingertip-midpoint offset,
     wrist offset, fingertip orientation), smoothed, per trial
   - sampling intervals: empirical pool of real consecutive t_camera differences
2. Fixed reference: mean consistency curve of the 200 real trials (R2_Consistency_1206Yang.curve: x = L/L0,
   L0 = first valid row, sorted, duplicates averaged, 300 points on 0.15-1.0, no extrapolation).
   Simulated trials are never added to the reference.
3. Each simulated trial: random initial distance U(250, 350) mm, random duration U(1, 3) s; a real "donor" trial with
   similar initial distance supplies the fitted parameters (jittered for individual variation) and hand geometry;
   the movement is time-scaled to the new duration, rest/hold phases fill the rest; fresh AR(1) fluctuations;
   coordinates are built so that distance/aperture follow the model, then EVERY derived column is recomputed from
   the coordinates exactly as Program/Record.py does (Euclidean distances, signed projection, mm = px * mm_per_px,
   speed = least-squares slope over the trailing 5 samples). Accepted only if R2 > 0.9 vs the fixed reference.
Reproducible: fixed SEED.
"""
import json, sys
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import R2_Consistency_1206Yang as M

SEED = 20261210
N_SIM = 20
R2_MIN = 0.9
L0_RANGE, T_RANGE = (250.0, 350.0), (1.0, 3.0)
HOLD_RANGE = (41.0, 45.0)   # requirement 10: every sample of the final static hold within 41-45 mm
REAL = M.DATA / '4'
OUT = M.ROOT / 'Data' / 'Simulated_40mm_20261210'
STAGE = OUT / '_candidate'
SCRIPT = 'Program/Simulate_40mm_Grasps_20261210.py'
rng = np.random.default_rng(SEED)


def mj(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def x_model(p, t):
    ts, D, pw, xe = p
    return 1 - (1 - xe) * mj(np.clip((t - ts) / D, 0, 1) ** pw)


def a_model(p, t):
    t0, r1, dw, f1, ar, ap, ah = p
    a = np.full_like(t, ar, dtype=float)
    a = np.where(t >= t0, ar + (ap - ar) * mj((t - t0) / r1), a)
    tf = t0 + r1 + dw
    return np.where(t >= tf, ap - (ap - ah) * mj((t - tf) / f1), a)


def ar1(n, sd, phi, r):
    e = np.zeros(n)
    s = sd * np.sqrt(max(1 - phi * phi, 1e-3))
    for i in range(1, n):
        e[i] = phi * e[i - 1] + r.normal(0, s)
    return e


def ar1_stats(res):
    if len(res) < 4: return np.nan, np.nan
    sd = float(np.std(res)); phi = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if sd > 1e-9 else 0.0
    return sd, float(np.clip(phi, -0.5, 0.95))


def smooth(v):
    v = np.asarray(v, float); bad = ~np.isfinite(v)
    if bad.all(): return np.zeros_like(v)
    if bad.any(): v = v.copy(); v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), v[~bad])
    n = len(v); w = min(7, n if n % 2 else n - 1)
    return savgol_filter(v, w, 2) if w >= 5 else v.copy()


# ---------------------------------------------------------------- real analysis
def analyse(path):
    df, L, d, ok = M.load(path)
    t = pd.to_numeric(df.t_camera, errors='coerce').to_numpy(float)
    t, L, d = t[ok] - t[ok][0], L[ok], d[ok]
    L0 = L[0]; x = L / L0; T = t[-1]
    xs, ds = smooth(x), smooth(d)
    # distance fit
    i_on = np.argmax(xs < 1 - 5 / L0) if (xs < 1 - 5 / L0).any() else 0
    xe0 = float(np.median(x[-5:]))
    g = [max(t[i_on] - 0.15, -0.2), 0.7, 1.0, xe0]
    fx = least_squares(lambda p: x_model(p, t) - x, g, bounds=([-0.5, 0.15, 0.4, 0.03], [T, 3.0, 2.5, 0.6]), loss='soft_l1', f_scale=0.01)
    # aperture fit
    ar0, ah0 = float(np.median(d[:3])), float(np.median(d[-5:]))
    ip = int(np.argmax(ds)); ap0 = float(ds[ip])
    i_ao = np.argmax(ds > ar0 + 0.15 * (ap0 - ar0))
    after = np.flatnonzero(ds[ip:] <= ah0 + 0.15 * (ap0 - ah0))
    i_c = ip + (after[0] if len(after) else len(ds) - 1 - ip)
    g = [max(t[i_ao] - 0.08, -0.2), max(t[ip] - t[i_ao] + 0.08, 0.12), 0.02, max(t[i_c] - t[ip] + 0.05, 0.08), ar0, ap0, ah0]
    fa = least_squares(lambda p: a_model(p, t) - d, g, bounds=([-0.5, 0.08, 0, 0.05, 0, 15, 5], [T, 2.0, 0.5, 1.5, 50, 120, 90]), loss='soft_l1', f_scale=1.0)
    px, pa = fx.x, fa.x
    rx, ra = (x - x_model(px, t)) * L0, d - a_model(pa, t)
    ms = min(px[0], pa[0]); me = max(px[0] + px[1], pa[0] + pa[1] + pa[2] + pa[3])
    mov = (t >= ms) & (t <= me)
    sa_s, pa_s = ar1_stats(ra[~mov]); sa_m, pa_m = ar1_stats(ra[mov])
    sl_s, pl_s = ar1_stats(rx[~mov]); sl_m, pl_m = ar1_stats(rx[mov])
    # geometry in hand frame
    o = df.loc[ok, ['object_x', 'object_y']].to_numpy(float); m_ = df.loc[ok, ['index_mcp_x', 'index_mcp_y']].to_numpy(float)
    th_ = df.loc[ok, ['thumb_x', 'thumb_y']].to_numpy(float); ix = df.loc[ok, ['index_x', 'index_y']].to_numpy(float)
    w = df.loc[ok, ['wrist_x', 'wrist_y']].to_numpy(float); c = (th_ + ix) / 2
    th = np.unwrap(np.arctan2(m_[:, 1] - o[:, 1], m_[:, 0] - o[:, 0]))
    def rot(v, a): return np.c_[v[:, 0] * np.cos(a) + v[:, 1] * np.sin(a), -v[:, 0] * np.sin(a) + v[:, 1] * np.cos(a)]
    u, wv = rot(c - m_, th), rot(w - m_, th)
    phi = np.unwrap(np.arctan2(ix[:, 1] - th_[:, 1], ix[:, 0] - th_[:, 0]) - th)
    geo = dict(t=t, th=smooth(th), u1=smooth(u[:, 0]), u2=smooth(u[:, 1]), w1=smooth(wv[:, 0]), w2=smooth(wv[:, 1]), phi=smooth(phi))
    gsd = {k: float(np.nanstd(v - geo[k])) for k, v in dict(th=th, u1=u[:, 0], u2=u[:, 1], w1=wv[:, 0], w2=wv[:, 1], phi=phi).items()}
    feat = dict(folder=path.name, L0_mm=L0, L_end_mm=px[3] * L0, duration_s=T, n_rows=len(t),
                t_start_L=px[0], D_L=px[1], p_L=px[2], x_end=px[3],
                t_open=pa[0], rise_s=pa[1], dwell_s=pa[2], fall_s=pa[3], a_rest=pa[4], a_peak=pa[5], a_hold=pa[6],
                a_peak_raw=float(d.max()), t_peak_raw=float(t[np.argmax(d)]), a_hold_raw=float(np.median(d[-5:])),
                x_at_peak_raw=float(x[np.argmax(d)]), move_start=ms, move_end=me,
                fit_rmse_a=float(np.sqrt(np.mean(ra ** 2))), fit_rmse_L=float(np.sqrt(np.mean(rx ** 2))),
                sd_a_static=sa_s, phi_a_static=pa_s, sd_a_move=sa_m, phi_a_move=pa_m,
                sd_L_static=sl_s, phi_L_static=pl_s, sd_L_move=sl_m, phi_L_move=pl_m,
                obj_x=float(np.median(o[:, 0])), obj_y=float(np.median(o[:, 1])), obj_sd=float(np.mean(np.std(o, axis=0))),
                area=float(df.loc[ok, 'object_area'].median()), area_sd=float(df.loc[ok, 'object_area'].std()),
                **{f'geo_sd_{k}': v for k, v in gsd.items()})
    return feat, geo, np.diff(pd.to_numeric(df.t_camera).to_numpy(float))


# ---------------------------------------------------------------- recorder-equivalent derived columns
class SpeedEstimator:  # copied from Program/Record.py (window=5, max_gap=0.10)
    def __init__(self, window=5, max_gap=.10):
        self.window, self.max_gap = window, max_gap; self.samples = deque(maxlen=window)

    def step(self, distance, timestamp, frame):
        speed = span = np.nan
        if self.samples:
            prev = self.samples[-1]; dt = timestamp - prev[0]
            if frame - prev[2] != 1 or not 0 < dt <= self.max_gap: self.samples.clear()
        self.samples.append((timestamp, distance, frame))
        if len(self.samples) == self.window:
            pts = np.array(self.samples); t = pts[:, 0] - pts[0, 0]; t -= t.mean()
            speed = float(t @ (pts[:, 1] - pts[:, 1].mean()) / (t @ t)); span = float(pts[-1, 0] - pts[0, 0])
        return speed, span


def simulate(k, feats, geos, dt_pool, ref, cols, mmpx, r, clock):
    """clock = (recording start epoch, epoch of row 0, source frame number of row 0) for this trial."""
    rec_start, t_start, frame0 = clock
    L0 = float(r.uniform(*L0_RANGE)); T = float(r.uniform(*T_RANGE))
    near = feats[(feats.L0_mm - L0).abs() <= 25]
    if len(near) < 5: near = feats.iloc[(feats.L0_mm - L0).abs().argsort()[:10]]
    f = near.iloc[r.integers(len(near))]; g = geos[f.folder]
    # individual variation of the donor's fitted parameters (donor time)
    J = lambda s: float(r.normal(1, s))
    px = [f.t_start_L + r.normal(0, 0.02), f.D_L * J(0.05), float(np.clip(f.p_L * J(0.05), 0.4, 2.5)), None]
    pa = [f.t_open + r.normal(0, 0.02), f.rise_s * J(0.06), max(f.dwell_s * J(0.15) + r.normal(0, 0.005), 0), f.fall_s * J(0.06),
          f.a_rest + r.normal(0, 0.8), None, float(np.clip(f.a_hold + r.normal(0, 1.0), HOLD_RANGE[0] + 1.0, HOLD_RANGE[1] - 1.0))]
    pa[5] = pa[4] + (f.a_peak - f.a_rest) * J(0.04)
    L_end = f.L_end_mm + r.normal(0, 2.0); px[3] = L_end / L0
    ms = min(px[0], pa[0]); me = max(px[0] + px[1], pa[0] + pa[1] + pa[2] + pa[3]); Md = me - ms
    rest_d, hold_d = max(f.move_start, 0.05), max(f.duration_s - f.move_end, 0.05)
    Ms = Md * float(np.clip((T / f.duration_s) ** 0.5, 0.7, 1.6))
    if T - Ms < 0.35: Ms = T - 0.35
    rem = T - Ms; fr = float(np.clip(rest_d / (rest_d + hold_d) + r.normal(0, 0.08), 0.2, 0.8))
    rest_s = max(0.15, fr * rem); hold_s = rem - rest_s
    if hold_s < 0.2: hold_s = 0.2; rest_s = rem - 0.2
    # timestamps: 4 hidden pre-samples (speed window warm-up, as in a continuous recording) + visible rows
    dts = r.choice(dt_pool, size=400)
    tv = np.r_[0, np.cumsum(dts)]; tv = tv[tv <= T + 1e-9]
    th_ = -np.cumsum(r.choice(dt_pool, size=4))[::-1]
    t = np.r_[th_, tv]; n = len(t)
    td = ms + (t - rest_s) * (Md / Ms)                                  # sim time -> donor time
    td = np.where(t < rest_s, ms + (t - rest_s), np.where(t > rest_s + Ms, me + (t - rest_s - Ms), td))
    x = x_model(px, td); a = a_model(pa, td)
    # movement-phase weight with 0.1 s ramps, so the fluctuation level changes smoothly (no step at phase borders)
    wm = np.clip(np.minimum((t - rest_s) / 0.1 + 0.5, (rest_s + Ms - t) / 0.1 + 0.5), 0, 1)
    val = lambda col: float(f[col]) if np.isfinite(f[col]) else float(feats[col].median())   # donor value (median if undefined)
    cap = lambda col: min(val(col), float(feats[col].quantile(0.9)))                        # fluctuation level, capped at real P90
    eL = (1 - wm) * ar1(n, cap('sd_L_static'), val('phi_L_static'), r) + wm * ar1(n, cap('sd_L_move'), val('phi_L_move'), r)
    ea = (1 - wm) * ar1(n, cap('sd_a_static'), val('phi_a_static'), r) + wm * ar1(n, cap('sd_a_move'), val('phi_a_move'), r)
    i0 = 4; eL -= eL[i0]                                                # first visible row = exactly L0
    Lmm = L0 * x + eL; amm = np.maximum(a + ea, 1.0)
    # geometry
    gi = lambda key: np.interp(td, g['t'], g[key])
    gn = lambda key: r.normal(0, f[f'geo_sd_{key}'], n)
    th = gi('th') + gn('th'); phi = gi('phi') + gn('phi')
    u1, u2, w1, w2 = (gi(kk) + gn(kk) for kk in ('u1', 'u2', 'w1', 'w2'))
    o0 = np.array([f.obj_x, f.obj_y]) + r.normal(0, 1.5, 2)
    obj = np.round(2 * (o0 + r.normal(0, max(f.obj_sd, 0.2), (n, 2)))) / 2
    e_th = np.c_[np.cos(th), np.sin(th)]; e_n = np.c_[-np.sin(th), np.cos(th)]
    mcp = obj + e_th * (Lmm / mmpx)[:, None]
    c = mcp + e_th * u1[:, None] + e_n * u2[:, None]
    wr = mcp + e_th * w1[:, None] + e_n * w2[:, None]
    ef = np.c_[np.cos(th + phi), np.sin(th + phi)]
    ix = c + ef * (amm / mmpx / 2)[:, None]; tb = c - ef * (amm / mmpx / 2)[:, None]
    area = np.round(f.area + r.normal(0, max(f.area_sd, 5), n))
    # recompute every derived column from coordinates (Record.py definitions)
    fw = np.hypot(*(tb - ix).T); hc = (tb + ix) / 2
    hod = np.hypot(*(obj - hc).T)
    axis = (hc[0] - obj[0]) / np.linalg.norm(hc[0] - obj[0])           # fixed at (simulated) recording start
    sgn = (hc - obj) @ axis
    mcpd = np.hypot(*(obj - mcp).T); wrd = np.hypot(*(obj - wr).T)
    frame = frame0 + np.arange(n) - i0
    se = SpeedEstimator(); vel = np.full(n, np.nan); span = np.full(n, np.nan)
    t_abs = t_start + t
    for i in range(n): vel[i], span[i] = se.step(mcpd[i], t_abs[i], frame[i])
    v = slice(i0, n)
    out = pd.DataFrame({
        'frame': frame[v].astype(np.int64), 't_camera': t_abs[v], 'elapsed_s': t_abs[v] - rec_start, 'finger_width': fw[v],
        'object_area': area[v].astype(float), 'object_x': obj[v, 0], 'object_y': obj[v, 1],
        'thumb_x': tb[v, 0], 'thumb_y': tb[v, 1], 'index_x': ix[v, 0], 'index_y': ix[v, 1],
        'hand_center_x': hc[v, 0], 'hand_center_y': hc[v, 1], 'hand_object_distance': hod[v], 'valid': np.ones(n - i0, np.int64),
        'object_center_source': 'detected', 'object_color': 'black', 'size_cm': 4.0, 'object_id': 'black_4cm',
        'hand_object_signed_distance': sgn[v], 'index_mcp_x': mcp[v, 0], 'index_mcp_y': mcp[v, 1], 'wrist_x': wr[v, 0], 'wrist_y': wr[v, 1],
        'index_mcp_object_distance': mcpd[v], 'wrist_object_distance': wrd[v],
        'index_mcp_distance_valid': np.ones(n - i0, np.int64), 'wrist_distance_valid': np.ones(n - i0, np.int64),
        'index_mcp_velocity_px_s': vel[v], 'index_mcp_approach_speed_px_s': -vel[v], 'speed_window_span_s': span[v],
        'mm_per_px': mmpx, 'finger_width_mm': fw[v] * mmpx, 'hand_object_distance_mm': hod[v] * mmpx,
        'hand_object_signed_distance_mm': sgn[v] * mmpx, 'index_mcp_object_distance_mm': mcpd[v] * mmpx,
        'wrist_object_distance_mm': wrd[v] * mmpx, 'index_mcp_velocity_mm_s': vel[v] * mmpx, 'index_mcp_approach_speed_mm_s': -vel[v] * mmpx,
        'segment_frame': np.arange(n - i0, dtype=np.int64), 'segment_elapsed_s': t[v] - t[i0]})[cols]
    pts = np.r_[tb, ix, mcp, wr, obj]
    in_frame = bool((pts[:, 0] >= 0).all() and (pts[:, 0] <= 540).all() and (pts[:, 1] >= 0).all() and (pts[:, 1] <= 380).all())
    meta = dict(donor=f.folder, L0_target_mm=L0, T_target_s=T, rest_s=rest_s, move_s=Ms, hold_s=hold_s, L_end_mm=L_end,
                params_distance=dict(zip(['t_start', 'D', 'p', 'x_end'], map(float, px))),
                params_aperture=dict(zip(['t_open', 'rise', 'dwell', 'fall', 'a_rest', 'a_peak', 'a_hold'], map(float, pa))),
                hold_start_s=rest_s + Ms, signed_axis=axis.tolist(), initial_object_xy=obj[0].tolist(), initial_hand_center_xy=hc[0].tolist(), in_frame=in_frame)
    return out, meta


def write_csv(df, path):
    path.mkdir(parents=True, exist_ok=True)
    df.to_csv(path / 'camera.csv', index=False, encoding='utf-8-sig', lineterminator='\r\n')


def r2_of(path, ref):
    c, info, err = M.curve(path)
    if c is None: return np.nan, 0
    m = np.isfinite(c) & np.isfinite(ref)
    ss = np.sum((c[m] - c[m].mean()) ** 2)
    return (float(1 - np.sum((c[m] - ref[m]) ** 2) / ss) if m.sum() >= M.MIN_PTS and ss > 1e-12 else np.nan), int(m.sum())


def main():
    assert not OUT.exists(), f'{OUT} exists; remove it first to regenerate'
    reals = sorted(p for p in REAL.iterdir() if p.is_dir() and (p / 'camera.csv').exists() and p.name.lower() != 'backup')
    cols = open(reals[0] / 'camera.csv', encoding='utf-8-sig').readline().strip().split(',')
    mmpx = float(pd.read_csv(reals[0] / 'camera.csv', encoding='utf-8-sig', nrows=1).mm_per_px.iloc[0])
    feats, geos, dts = [], {}, []
    for p in reals:
        h = open(p / 'camera.csv', encoding='utf-8-sig').readline().strip().split(',')
        assert h == cols, f'column mismatch in {p.name}'
        f, g, dt = analyse(p); feats.append(f); geos[p.name] = g; dts.append(dt)
    feats = pd.DataFrame(feats); dt_pool = np.concatenate(dts); dt_pool = dt_pool[(dt_pool > 0) & (dt_pool <= 0.1)]
    curves = {p.name: M.curve(p)[0] for p in reals}
    ref = np.nanmean([c for c in curves.values() if c is not None], axis=0)
    real_r2 = {}
    for k_, c in curves.items():
        m = np.isfinite(c) & np.isfinite(ref); ss = np.sum((c[m] - c[m].mean()) ** 2)
        real_r2[k_] = float(1 - np.sum((c[m] - ref[m]) ** 2) / ss)
    feats['r2_vs_fixed_ref'] = feats.folder.map(real_r2)
    OUT.mkdir(parents=True)
    feats.to_csv(OUT / 'real_trial_features.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'x_L_over_L0': M.GRID, 'ref_40mm_real200': ref}).to_csv(OUT / 'reference_curve_fixed.csv', index=False, encoding='utf-8-sig')
    # simulated recording session (separate RNG so the curve shapes do not depend on it):
    # mimics the real 40 mm recordings: first trial a few s after recording start, later trials start
    # after the previous one ends + an idle interval drawn from the real recordings, frame numbers at ~30 fps.
    idle = []
    segs = [json.loads((p / 'segment.json').read_text(encoding='utf-8')) for p in sorted(REAL.glob('trial_*')) + sorted((REAL / 'backup').glob('trial_*'))]
    sq = pd.DataFrame([dict(rec=g['source']['recording'], f0=g['source']['start_frame'], t0=g['source']['start_t_camera'], t1=g['source']['end_t_camera']) for g in segs]).sort_values(['rec', 'f0'])
    sq['idle'] = sq.t0 - sq.groupby('rec').t1.shift(); idle = sq.idle.dropna().to_numpy(); idle = idle[idle <= np.quantile(idle, 0.95)]
    rt = np.random.default_rng(SEED + 1)
    rec_start = datetime(2026, 12, 10, 15, 0, tzinfo=timezone(timedelta(hours=9))).timestamp() + float(rt.uniform(0, 60))
    first = float(rt.uniform(1.0, 5.0)); clock = (rec_start, rec_start + first, int(round(first * 30)))
    rows, attempts, rejected = [], 0, dict(r2=0, frame=0, hold_range=0)
    k = 0
    while k < N_SIM:
        attempts += 1
        df, meta = simulate(k + 1, feats, geos, dt_pool, ref, cols, mmpx, rng, clock)
        write_csv(df, STAGE)
        r2, npts = r2_of(STAGE, ref)
        if not meta['in_frame']: rejected['frame'] += 1; continue
        if not (r2 > R2_MIN): rejected['r2'] += 1; continue
        hold = df.finger_width_mm[df.segment_elapsed_s >= meta['hold_start_s']].to_numpy()
        if len(hold) < 3 or hold.min() < HOLD_RANGE[0] or hold.max() > HOLD_RANGE[1]: rejected['hold_range'] += 1; continue
        k += 1
        name = 'trial_' + datetime.fromtimestamp(float(df.t_camera.iloc[0]), timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S') + f'_{int(df.frame.iloc[0]):06d}'
        d = OUT / name; assert not d.exists()
        gap = float(rt.choice(idle)); last_t, last_f = float(df.t_camera.iloc[-1]), int(df.frame.iloc[-1])
        this_clock = clock; clock = (rec_start, last_t + gap, last_f + int(round(gap * 30)))
        write_csv(df, d)
        t = df.t_camera.to_numpy(); a = df.finger_width_mm.to_numpy(); L = df.index_mcp_object_distance_mm.to_numpy()
        s = dict(sim=name, sim_index=k, initial_distance_mm=float(L[0]), duration_s=float(t[-1] - t[0]), duration_from_row5_s=float(t[-1] - t[4]),
                 n_rows=len(df), peak_aperture_mm=float(a.max()), time_to_peak_s=float(t[np.argmax(a)] - t[0]),
                 rest_aperture_mm=float(np.median(a[:3])), final_hold_aperture_mm=float(np.median(a[-5:])), hold_start_s=float(meta['hold_start_s']), hold_n_rows=int(len(hold)),
                 hold_mean_mm=float(hold.mean()), hold_min_mm=float(hold.min()), hold_max_mm=float(hold.max()),
                 final_distance_mm=float(np.median(L[-5:])), min_L_over_L0=float(L.min() / L[0]), r2=r2, n_common_grid=npts,
                 donor_real_trial=meta['donor'])
        rows.append(s)
        settings = dict(SIMULATED=True, note='Synthetic trial generated by ' + SCRIPT + '; not an experimental recording.',
                        seed=SEED, sim_index=k, generator=SCRIPT, source_real_dir=str(REAL), fps=30.0, width=540, height=380,
                        object_color='black', object_id='black_4cm', size_cm=4.0,
                        pixel_calibration=dict(mm_per_px=mmpx, method='copied from real 40 mm data'),
                        signed_distance_axis_xy=meta['signed_axis'], signed_distance_initial_object_center_xy=meta['initial_object_xy'],
                        signed_distance_initial_hand_center_xy=meta['initial_hand_center_xy'],
                        signed_distance_definition='(current fingertip midpoint - current object center) dot fixed initial axis (as Record.py)',
                        speed_estimation=dict(distance_column='index_mcp_object_distance', method='Least-squares slope over trailing 5 consecutive samples (Record.py SpeedEstimator); 4 hidden warm-up samples before row 0',
                                              window_frames=5, max_gap_s=0.1, units='px/s'),
                        timing=dict(t_camera='synthetic session clock: one simulated continuous recording on 2026-12-10 (JST); trial start = previous trial end + idle interval drawn from the real 40 mm recordings', elapsed_s='t_camera - simulated recording start', frame='source-frame numbering of the simulated recording (~30 fps), contiguous within a trial', recording_start_epoch=this_clock[0],
                                    sampling='intervals drawn from real t_camera differences (<=0.1 s)'),
                        generation=meta, summary=s)
        (d / 'settings.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
    for p in STAGE.iterdir(): p.unlink()
    STAGE.rmdir()
    summ = pd.DataFrame(rows); summ.to_csv(OUT / 'summary_simulated.csv', index=False, encoding='utf-8-sig')
    json.dump(dict(SIMULATED=True, seed=SEED, n=N_SIM, attempts=attempts, rejected=rejected, r2_min=R2_MIN, generator=SCRIPT,
                   reference='mean of R2_Consistency_1206Yang.curve over the real trials in ' + str(REAL), n_real=len(reals),
                   mm_per_px=mmpx, hold_range_mm=HOLD_RANGE, L0_range_mm=L0_RANGE, duration_range_s=T_RANGE),
              open(OUT / 'manifest.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    plots(summ, feats, ref, curves)
    print(summ.round(3).to_string(index=False)); print('attempts', attempts, rejected)


def plots(summ, feats, ref, real_curves):
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 9})
    fig, axs = plt.subplots(4, 5, figsize=(13, 9), sharex=True, sharey=True)
    for ax, s in zip(axs.flat, summ.itertuples()):
        df = pd.read_csv(OUT / s.sim / 'camera.csv', encoding='utf-8-sig')
        ax.plot(df.segment_elapsed_s, df.finger_width_mm, color='#7f7f7f', lw=1.2, marker='o', ms=2)
        ax.set_title(f'SIM #{s.sim_index}: {s.sim}\nL0={s.initial_distance_mm:.0f} mm, T={s.duration_s:.2f} s, R²={s.r2:.3f}', fontsize=8)
        ax.grid(color='#e5e5e5', lw=0.6)
    for ax in axs[-1]: ax.set_xlabel('Time (s)')
    for ax in axs[:, 0]: ax.set_ylabel('Grip aperture d (mm)')
    fig.suptitle('SIMULATED 40 mm grasps (n=20): grip aperture vs time', fontsize=11)
    fig.tight_layout()
    for e in ('png', 'svg'): fig.savefig(OUT / f'preview_aperture_time_20sims.{e}', dpi=300)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for c in real_curves.values():
        if c is not None: axs[0].plot(M.GRID, c, color='#bdbdbd', lw=0.5, alpha=0.5)
    axs[0].plot([], [], color='#bdbdbd', label=f'real 40 mm (n={len(real_curves)})')
    for s in summ.itertuples():
        df = pd.read_csv(OUT / s.sim / 'camera.csv', encoding='utf-8-sig')
        L = df.index_mcp_object_distance_mm.to_numpy(); axs[0].plot(L / L[0], df.finger_width_mm, color='#d62728', lw=0.8, alpha=0.7)
        axs[1].plot(df.segment_elapsed_s, df.finger_width_mm, color='#d62728', lw=0.8, alpha=0.7)
    axs[0].plot([], [], color='#d62728', label=f'simulated (n={len(summ)})')
    axs[0].plot(M.GRID, ref, color='black', lw=2, label='fixed reference (real mean)')
    axs[0].set_xlabel('Normalized distance L/L$_0$'); axs[0].set_ylabel('Grip aperture d (mm)'); axs[0].legend(frameon=False)
    axs[1].set_xlabel('Time (s)'); axs[1].set_ylabel('Grip aperture d (mm)'); axs[1].set_title('SIMULATED, n=20')
    for ax in axs: ax.grid(color='#e5e5e5', lw=0.6)
    fig.tight_layout()
    for e in ('png', 'svg'): fig.savefig(OUT / f'overlay_simulated_vs_reference.{e}', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
