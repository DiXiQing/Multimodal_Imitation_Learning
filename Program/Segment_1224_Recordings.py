"""Segment the 2026-12-24 continuous TopView grasp recordings into single approach-grasp trials.

Scope: real-motion segmentation and data-integrity checks only (no model, no R^2/error screening).
Raw recordings under Data/TopView are read only. Exports go to Data/1221_Li/{2,3,4},
next to the 2026-12-21 trials, which are never modified. Detection is identical to Segment_1221_Recordings.py.
Measurements are copied verbatim (CSV strings and JPEG bytes); only segment_frame and
segment_elapsed_s are added. No smoothing, interpolation, resampling or time stretching.

Usage:
  python Program/Segment_1224_Recordings.py --dry-run     # detect + audit + plots, no export
  python Program/Segment_1224_Recordings.py               # full run (incremental, never overwrites)
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'Program' / '.mplconfig'))
import argparse, csv, json, hashlib, shutil, re, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone, timedelta
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATE = '20261224'
SRC_ROOT = ROOT / 'Data' / 'TopView'
DEST_ROOT = ROOT / 'Data' / '1221_Li'
REPORT_DIR = ROOT / 'Report' / 'Segmentation_1224'
REPORT_JSON = ROOT / 'Report' / 'Segmentation_1224_Summary.json'
REPORT_MD = ROOT / 'Report' / 'Segmentation_1224_Summary.md'
JST = timezone(timedelta(hours=9))
DIST = 'index_mcp_object_distance_mm'
APER = 'finger_width_mm'
ALGO_VERSION = '1224-v1 (detection = 1221-v1)'

# All thresholds in mm (1.2 mm/px for every recording of this batch) or frames.
P = dict(
    hysteresis_low=0.35, hysteresis_high=0.65,   # fraction of (far-near) range for approach/withdraw state
    stationary_mm=3.0,          # |d[k+1]-d[k-1]| below this = stationary distance sample
    far_onset_drop_mm=5.0,      # distance onset: first frame below far baseline - this
    settle_tol_mm=8.0,          # previous withdrawal settled when within far baseline - this
    settle_aperture_mm=6.0,     # ... and aperture within far-rest aperture + this
    aperture_onset_mm=4.0,      # aperture onset: first frame above rest aperture + this
    pre_frames=10, min_pre_frames=6,
    pre_quiet_d_mm=10.0, pre_quiet_a_mm=6.0,
    closure_win=5, closure_a_ptp=3.0, closure_d_ptp=4.0, closure_near_mm=12.0,
    closure_target_tol=3.0, closure_min_drop=8.0,
    hold_frames=10, min_hold_frames=3,
    release_a_mm=6.0, release_d_mm=6.0,
    rerise_mm=15.0, jump_mm=54.0, max_gap_s=0.1,
    max_approach_frames=90, near_excess_mm=25.0, min_excursion_mm=10.0,
    max_missing_run=2, max_missing_total=3,
    second_approach_rise_mm=40.0,
    rise_start_mm=1.5, max_aperture_lead_frames=15, aperture_spike_mm=10.0, hold_a_ptp=8.0,
)

SIZE_FROM_NAME = re.compile(r'Size_(\d)cm')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def runs(mask):
    e = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(e == 1).tolist(), (np.flatnonzero(e == -1) - 1).tolist()))


def count_video_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, None
    meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n, meta


def jst(t):
    return datetime.fromtimestamp(float(t), JST).isoformat(timespec='milliseconds')


# ---------------------------------------------------------------- audit
def load(src):
    settings = json.loads((src / 'settings.json').read_text(encoding='utf-8-sig'))
    with (src / 'camera.csv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    return settings, fields, rows


def audit(src, settings, fields, rows, decode_video=True):
    col = lambda k: np.array([fnum(r.get(k)) for r in rows])
    t, frame = col('t_camera'), col('frame')
    dt = np.diff(t)
    scale = (settings.get('pixel_calibration') or {}).get('mm_per_px')
    valid = np.array([r.get('valid') == '1' and r.get('index_mcp_distance_valid') == '1' for r in rows])
    d, a = col(DIST), col(APER)
    usable = valid & np.isfinite(d) & np.isfinite(a)
    res = dict(source=src.name, rows=len(rows))
    res['timestamps_strictly_increasing'] = bool(np.all(dt > 0))
    res['frames_contiguous'] = bool(np.all(np.diff(frame) == 1))
    res['first_frame'] = int(frame[0]); res['last_frame'] = int(frame[-1])
    res['duration_s'] = float(t[-1] - t[0])
    res['actual_rate_hz'] = float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 else None
    res['dt_median_s'] = float(np.median(dt)) if len(dt) else None
    res['dt_max_s'] = float(dt.max()) if len(dt) else None
    res['gaps_over_0p1s'] = [dict(after_frame=int(frame[i]), gap_s=float(dt[i])) for i in np.flatnonzero(dt > P['max_gap_s'])]
    res['settings_fps'] = settings.get('fps')
    res['valid_rate'] = float(valid.mean())
    res['usable_rate'] = float(usable.mean())
    miss = runs(~usable)
    res['longest_missing_run_frames'] = max((e - s + 1 for s, e in miss), default=0)
    # calibration
    cal = dict(mm_per_px=scale, method=(settings.get('pixel_calibration') or {}).get('method'))
    ok = scale is not None and float(scale) > 0
    if ok:
        for mm, px in [(DIST, 'index_mcp_object_distance'), (APER, 'finger_width')]:
            x, y = col(px), col(mm)
            m = np.isfinite(x) & np.isfinite(y)
            cal[mm + '_equals_px_times_scale'] = bool(np.allclose(y[m], x[m] * float(scale), rtol=1e-6, atol=1e-6))
        sc = col('mm_per_px')
        cal['csv_mm_per_px_column_matches'] = bool(np.allclose(sc[np.isfinite(sc)], float(scale)))
        xy = np.hypot(col('index_mcp_x') - col('object_x'), col('index_mcp_y') - col('object_y'))
        dp = col('index_mcp_object_distance')
        m = np.isfinite(xy) & np.isfinite(dp)
        cal['distance_is_mcp_object_euclidean'] = bool(np.allclose(dp[m], xy[m], rtol=1e-6, atol=1e-4))
    cal['ok'] = bool(ok and all(v for k, v in cal.items() if isinstance(v, bool)))
    res['calibration'] = cal
    # size label consistency
    m = SIZE_FROM_NAME.search(src.name)
    name_cm = float(m.group(1)) if m else None
    csv_sizes = sorted({r.get('size_cm') for r in rows})
    csv_ids = sorted({r.get('object_id') for r in rows})
    area = col('object_area')
    edge = float(np.sqrt(np.nanmedian(area)) * float(scale)) if ok else None
    size = dict(dirname_cm=name_cm, settings_size_cm=settings.get('size_cm'), settings_object_id=settings.get('object_id'),
                settings_color=settings.get('object_color'), csv_size_cm=csv_sizes, csv_object_id=csv_ids,
                median_object_mask_edge_mm=edge)
    conflicts = []
    if settings.get('size_cm') is None or float(settings['size_cm']) != name_cm:
        conflicts.append('settings.size_cm differs from directory name')
    if any(fnum(s) != name_cm for s in csv_sizes):
        conflicts.append('camera.csv size_cm differs from directory name')
    if settings.get('object_id') and f'{int(name_cm)}cm' not in settings['object_id']:
        conflicts.append('settings.object_id differs from directory name')
    size['conflicts'] = conflicts
    res['size_check'] = size
    # images
    fdir = src / 'frames'
    imgs = {p.name for p in fdir.glob('*.jpg')}
    expected = {f'frame_{int(f):06d}.jpg' for f in frame}
    res['image_count'] = len(imgs)
    res['images_missing_for_csv_rows'] = len(expected - imgs)
    res['images_without_csv_row'] = len(imgs - expected)
    # video
    vid = src / 'recorded_video.mp4'
    if vid.exists() and decode_video:
        n, meta = count_video_frames(vid)
        res['video_decoded_frames'] = n; res['video_meta_frames'] = meta
        res['video_matches_csv'] = n == len(rows)
    elif not vid.exists():
        res['video_decoded_frames'] = None; res['video_matches_csv'] = False
    issues = []
    if not res['timestamps_strictly_increasing']: issues.append('timestamps not strictly increasing')
    if not res['frames_contiguous']: issues.append('frame numbers not contiguous')
    if res['gaps_over_0p1s']: issues.append(f"{len(res['gaps_over_0p1s'])} timestamp gaps >0.1 s (max {res['dt_max_s']:.3f} s)")
    if res['images_missing_for_csv_rows'] or res['images_without_csv_row']: issues.append('frame images do not match CSV rows')
    if res.get('video_matches_csv') is False: issues.append(f"recorded_video decoded {res.get('video_decoded_frames')} frames vs CSV {len(rows)} rows")
    if not cal['ok']: issues.append('mm calibration check failed')
    if conflicts: issues.extend('size label: ' + c for c in conflicts)
    if res['usable_rate'] < 0.95: issues.append(f"detection usable rate {res['usable_rate']:.1%}")
    if len(rows) < 100: issues.append(f'very short recording ({len(rows)} rows)')
    res['issues'] = issues
    return res


# ---------------------------------------------------------------- detection
def detect(rows):
    n = len(rows)
    col = lambda k: np.array([fnum(r.get(k)) for r in rows])
    valid = np.array([r.get('valid') == '1' and r.get('index_mcp_distance_valid') == '1' for r in rows])
    d, a, t = col(DIST), col(APER), col('t_camera')
    ok = valid & np.isfinite(d) & np.isfinite(a)
    d = np.where(ok, d, np.nan); a = np.where(ok, a, np.nan)
    if ok.sum() < 30:
        return [], dict(reason='too few valid frames')
    near_level, far_level = np.nanpercentile(d, 5), np.nanpercentile(d, 95)
    rng = far_level - near_level
    info = dict(near_level_mm=float(near_level), far_level_mm=float(far_level))
    if rng < 100:
        info['reason'] = 'distance range <100 mm; no approach cycles'
        return [], info
    lo_thr, hi_thr = near_level + P['hysteresis_low'] * rng, near_level + P['hysteresis_high'] * rng
    mid = (near_level + far_level) / 2
    info.update(low_threshold_mm=float(lo_thr), high_threshold_mm=float(hi_thr))
    # hysteresis state machine on valid samples
    state = None; downs = []; ups = []
    for i in range(n):
        if not ok[i]:
            continue
        if state is None:
            state = 'near' if d[i] < lo_thr else 'far'
            continue
        if state == 'far' and d[i] < lo_thr:
            state = 'near'; downs.append(i)
        elif state == 'near' and d[i] > hi_thr:
            state = 'far'; ups.append(i)
    info['approach_crossings'] = len(downs)
    stationary = np.zeros(n, bool)
    stationary[1:-1] = np.abs(d[2:] - d[:-2]) < P['stationary_mm']
    events = []
    for k, c in enumerate(downs):
        prev_up = max([u for u in ups if u < c], default=None)
        next_up = min([u for u in ups if u > c], default=None)
        prev_down = downs[k - 1] if k else None
        lo = prev_up if prev_up is not None else 0
        if prev_down is not None and prev_up is None:
            lo = prev_down
        hi = next_up if next_up is not None else n
        flags, notes = [], []
        if prev_up is None and k > 0:
            flags.append('previous near phase never withdrew past threshold; boundary uncertain')
        # far baseline from stationary far samples closest to the approach
        far_idx = [i for i in range(lo, c) if ok[i] and d[i] > mid and stationary[i]]
        far_idx = far_idx[-30:]
        if len(far_idx) < 3:
            flags.append('no stationary far rest before approach')
            cand = [i for i in range(lo, c) if ok[i] and d[i] > mid]
            if not cand:
                flags.append('no far samples before approach')
                cand = list(range(max(lo, c - 10), c))
            far_idx = cand
        b_d = float(np.nanmedian(d[far_idx])) if np.isfinite(d[far_idx]).any() else float(far_level)
        a_rest = float(np.nanmedian(a[far_idx])) if np.isfinite(a[far_idx]).any() else np.nan
        # distance onset: first frame of the final descent below baseline - tol
        kk = [i for i in range(lo, c) if ok[i] and d[i] >= b_d - P['far_onset_drop_mm']]
        onset_d = (kk[-1] + 1) if kk else lo
        # settle point after previous withdrawal
        settle = None
        for f in range(lo, onset_d):
            w = slice(f, f + 3)
            if f + 3 <= onset_d and ok[w].all() and np.all(d[w] >= b_d - P['settle_tol_mm']) and stationary[w].all() \
                    and (not np.isfinite(a_rest) or np.all(a[w] <= a_rest + P['settle_aperture_mm'])):
                settle = f
                break
        if settle is None:
            settle = onset_d
            if lo > 0 or onset_d > 0:
                flags.append('previous withdrawal not settled before approach')
        # approach opening peak: search only until the hand first reaches the object, so the
        # later release/re-opening spike (often larger) is never taken as the approach peak
        near_floor = float(np.nanmin(d[c:hi])) if np.isfinite(d[c:hi]).any() else np.nan
        reach = next((i for i in range(c, hi) if ok[i] and d[i] <= near_floor + P['closure_near_mm']), c)
        hi_peak = min(hi, reach + 6, n)
        seg = a[settle:hi_peak]
        if not np.isfinite(seg).any():
            continue
        peak = settle + int(np.nanargmax(seg))
        # aperture onset
        rest_vals = a[settle:min(onset_d, peak)]
        a_base = float(np.nanmedian(rest_vals)) if np.isfinite(rest_vals).any() else a_rest
        ka = [i for i in range(settle, peak) if ok[i] and a[i] <= a_base + P['aperture_onset_mm']]
        onset_a = (ka[-1] + 1) if ka else settle
        onset = max(settle, min(onset_d, onset_a))
        start = max(settle, onset - P['pre_frames'])
        # Review.py requires the first exported row to be valid
        while start < onset and not ok[start]:
            start += 1
        pre = onset - start
        # closure
        near_floor = float(np.nanmin(d[c:hi])) if np.isfinite(d[c:hi]).any() else np.nan
        near_a = a[peak:hi][d[peak:hi] <= near_floor + P['closure_near_mm']] if np.isfinite(near_floor) else a[peak:hi]
        target = float(np.nanpercentile(near_a, 25)) if np.isfinite(near_a).any() else np.nan
        W = P['closure_win']
        closure = None
        for i in range(peak + 1, hi - W + 1):
            w = slice(i, i + W)
            if not ok[w].all():
                continue
            if np.ptp(a[w]) <= P['closure_a_ptp'] and np.ptp(d[w]) <= P['closure_d_ptp'] \
                    and d[w].max() <= near_floor + P['closure_near_mm'] and a[i] <= a[peak] - P['closure_min_drop'] \
                    and a[w].max() <= target + P['closure_target_tol']:
                closure = i
                break
        ev = dict(crossing_row=c, withdraw_row=next_up, lo=lo, hi=hi, settle_row=settle, onset_row=onset,
                  onset_distance_row=onset_d, onset_aperture_row=onset_a, peak_row=peak, start_row=start,
                  pre_action_frames=pre, far_baseline_mm=b_d, rest_aperture_mm=a_rest, near_floor_mm=near_floor,
                  peak_aperture_mm=float(a[peak]))
        if closure is None:
            flags.append('no closure plateau (5 stable frames near object) found')
            end = min(hi, n) - 1
            # end before the withdrawal rise if it exists
            if next_up is not None:
                kd = [i for i in range(c, next_up) if ok[i] and d[i] <= near_floor + P['release_d_mm']]
                end = kd[-1] if kd else c
            ev.update(closure_row=None, closure_confirmed_row=None, release_row=None, end_row=end,
                      hold_frames=None, end_reason='no closure plateau; cut at last near frame before withdrawal')
        else:
            conf = closure + W - 1
            plateau = float(np.median(a[closure:closure + W]))
            near_base = float(np.median(d[closure:closure + W]))
            rel_a = rel_d = None
            for j in range(conf + 1, hi - 1):
                if ok[j] and ok[j + 1] and a[j] > plateau + P['release_a_mm'] and a[j + 1] > plateau + P['release_a_mm']:
                    rel_a = j; break
            for j in range(conf + 1, hi - 4):
                w = slice(j, j + 4)
                if ok[w].all() and np.all(d[w] > near_base + P['release_d_mm']) and d[j + 3] > d[j]:
                    rel_d = j; break
            if next_up is not None and rel_d is None:
                rel_d = next_up
            # back-track each release detection to the first frame of its monotone rise, so the
            # beginning of re-opening / withdrawal is not kept (normal +/- noise does not trigger)
            if rel_a is not None:
                while rel_a - 1 > conf and ok[rel_a - 1] and a[rel_a - 1] < a[rel_a] and a[rel_a - 1] > plateau + P['rise_start_mm']:
                    rel_a -= 1
            if rel_d is not None:
                while rel_d - 1 > conf and ok[rel_d - 1] and d[rel_d - 1] < d[rel_d] and d[rel_d - 1] > near_base + P['rise_start_mm']:
                    rel_d -= 1
            cands = [x for x in (rel_a, rel_d) if x is not None]
            release = min(cands) if cands else None
            limit = conf + P['hold_frames']
            if release is not None and release - 1 < limit:
                end = release - 1
                reason = ('aperture re-opening' if release == rel_a else 'distance sustained rise') + \
                         f' at source row {release}; cut immediately before'
            else:
                end = limit
                reason = f'{P["hold_frames"]} stable frames kept after closure confirmation'
                if release is not None:
                    reason += f' (re-opening/withdrawal begins {release - conf} frames after confirmation)'
            if end > n - 1:
                end = n - 1
                flags.append('recording ends before closure hold completed')
                reason = 'recording end'
            hold = end - conf
            if hold < P['min_hold_frames']:
                flags.append(f'closure plateau too short ({hold} frames after confirmation)')
            ev.update(closure_row=closure, closure_confirmed_row=conf, plateau_aperture_mm=plateau,
                      near_base_mm=near_base, release_row=release, release_aperture_row=rel_a,
                      release_distance_row=rel_d, end_row=end, hold_frames=hold, end_reason=reason)
            # multi-action checks between onset and closure
            if np.isfinite(a[peak]):
                thr = plateau + 0.5 * (a[peak] - plateau)
                seg_a = a[onset:conf + 1]
                high = runs(np.nan_to_num(seg_a, nan=-1) > thr)
                if len(high) >= 2:
                    for (s1, e1), (s2, e2) in zip(high, high[1:]):
                        between = seg_a[e1 + 1:s2]
                        if np.isfinite(between).any() and np.nanmin(between) < plateau + 3:
                            flags.append('two separate aperture openings before closure (repeated action?)')
                            break
            if onset_d - onset_a > P['max_aperture_lead_frames']:
                flags.append(f'aperture changed {onset_d - onset_a} frames before the hand started approaching (hesitation/early opening); onset uncertain')
            ha = a[conf:ev['end_row'] + 1]
            if np.isfinite(ha).any() and np.nanmax(ha) - np.nanmin(ha) > P['hold_a_ptp']:
                flags.append(f'aperture varies {np.nanmax(ha) - np.nanmin(ha):.1f} mm within kept closure plateau')
            if conf - onset > P['max_approach_frames']:
                flags.append(f'approach-to-closure lasts {conf - onset} frames (> {P["max_approach_frames"]}); boundary uncertain')
            if a[peak] - plateau < P['min_excursion_mm']:
                flags.append(f'aperture excursion {a[peak] - plateau:.1f} mm < {P["min_excursion_mm"]} mm')
            # un-segmented second approach hidden in the near phase after the cut
            if next_up is not None or hi == n:
                tail = d[end + 1:hi]
                if np.isfinite(tail).any():
                    rise = np.nanmax(tail) - near_base
                    if rise > P['second_approach_rise_mm'] and np.nanmin(tail[np.nanargmax(tail):]) < lo_thr:
                        notes.append('after the cut the hand partially withdrew and re-approached without crossing the withdraw threshold; that re-approach is not exported')
        s, e = start, ev['end_row']
        if e <= s:
            flags.append('empty segment'); e = s
            ev['end_row'] = e
        # generic integrity checks inside segment
        okw = ok[s:e + 1]
        miss_runs = runs(~okw)
        miss_total = int((~okw).sum())
        if miss_total:
            longest = max(r2 - r1 + 1 for r1, r2 in miss_runs)
            if longest > P['max_missing_run'] or miss_total > P['max_missing_total']:
                flags.append(f'detection lost: {miss_total} invalid frames (longest run {longest})')
            else:
                notes.append(f'{miss_total} isolated invalid frame(s) retained unchanged')
        ds = d[s:e + 1]
        jumps = np.abs(np.diff(ds))
        if np.isfinite(jumps).any() and np.nanmax(jumps) > P['jump_mm']:
            flags.append(f'distance jump {np.nanmax(jumps):.1f} mm/frame (> {P["jump_mm"]})')
        # one-frame aperture spike: a sample that departs from BOTH neighbours in the same direction
        sa = a[s:e + 1]
        if len(sa) >= 3:
            l, r_ = sa[1:-1] - sa[:-2], sa[1:-1] - sa[2:]
            spike = np.where((np.sign(l) == np.sign(r_)), np.fmin(np.abs(l), np.abs(r_)), 0)
            if np.isfinite(spike).any() and np.nanmax(spike) > P['aperture_spike_mm']:
                flags.append(f'one-frame aperture spike {np.nanmax(spike):.1f} mm (> {P["aperture_spike_mm"]}); possible landmark glitch')
        dts = np.diff(t[s:e + 1])
        if np.any(dts <= 0):
            flags.append('non-increasing timestamps')
        if np.any(dts > P['max_gap_s']):
            flags.append(f'timestamp gap {dts.max():.3f} s inside segment')
        cl = ev.get('closure_row') or c
        dd = d[onset:cl + 1]
        if np.isfinite(dd).any():
            runmin = np.fmin.accumulate(np.where(np.isfinite(dd), dd, np.inf))
            rr = np.nanmax(dd - runmin)
            if rr > P['rerise_mm']:
                flags.append(f'distance rises {rr:.1f} mm during approach (interrupted/repeated reach)')
        if np.isfinite(near_floor) and near_floor > near_level + P['near_excess_mm']:
            flags.append(f'closest distance {near_floor:.1f} mm much larger than recording near level {near_level:.1f} mm')
        if pre < P['min_pre_frames']:
            flags.append(f'pre-action rest only {pre} frames (< {P["min_pre_frames"]})')
        elif pre > 0:
            pd_, pa_ = d[start:onset], a[start:onset]
            if np.ptp(pd_[np.isfinite(pd_)]) > P['pre_quiet_d_mm'] or np.ptp(pa_[np.isfinite(pa_)]) > P['pre_quiet_a_mm']:
                flags.append('pre-action segment not quiet (distance/aperture moving)')
        if next_up is None and hi == n and ev.get('closure_row') is None:
            flags.append('recording ends during near phase')
        ev['review_flags'] = flags
        ev['notes'] = notes
        events.append(ev)
    # overlap guard between consecutive events
    for e1, e2 in zip(events, events[1:]):
        if e2['start_row'] <= e1['end_row']:
            e2['review_flags'].append(f"overlaps previous segment (start row {e2['start_row']} <= previous end {e1['end_row']})")
    return events, info


# ---------------------------------------------------------------- export
def export_segment(src, settings_path, fields, rows, ev, dest, fps):
    seg = rows[ev['start_row']:ev['end_row'] + 1]
    t0 = float(seg[0]['t_camera'])
    (dest / 'frames').mkdir(parents=True, exist_ok=False)
    with (dest / 'camera.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=[*fields, 'segment_frame', 'segment_elapsed_s'])
        w.writeheader()
        for i, r in enumerate(seg):
            w.writerow(dict(r, segment_frame=i, segment_elapsed_s=repr(float(r['t_camera']) - t0)))
    shutil.copy2(settings_path, dest / 'settings.json')
    writer = None
    try:
        for r in seg:
            name = f"frame_{int(r['frame']):06d}.jpg"
            s, tgt = src / 'frames' / name, dest / 'frames' / name
            shutil.copy2(s, tgt)
            im = cv2.imdecode(np.fromfile(tgt, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError(f'cannot decode {s}')
            if writer is None:
                h, w_ = im.shape[:2]
                writer = cv2.VideoWriter(str(dest / 'grasp_video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w_, h))
                if not writer.isOpened():
                    raise RuntimeError('VideoWriter failed')
            writer.write(im)
    finally:
        if writer is not None:
            writer.release()


def verify_segment(src, fields, rows, ev, dest):
    seg = rows[ev['start_row']:ev['end_row'] + 1]
    with (dest / 'camera.csv').open(encoding='utf-8-sig', newline='') as f:
        saved = list(csv.DictReader(f))
    imgs = sorted((dest / 'frames').glob('*.jpg'))
    n_vid, _ = count_video_frames(dest / 'grasp_video.mp4')
    fields_ok = len(saved) == len(seg) and all(all(x[k] == y[k] for k in fields) for x, y in zip(seg, saved))
    names_ok = [p.name for p in imgs] == [f"frame_{int(r['frame']):06d}.jpg" for r in seg]
    bytes_ok = names_ok and all(sha256(src / 'frames' / p.name) == sha256(p) for p in imgs)
    t = np.array([float(r['t_camera']) for r in saved])
    el = np.array([float(r['segment_elapsed_s']) for r in saved])
    rel_ok = bool(np.allclose(el, t - t[0], atol=1e-9)) and [int(r['segment_frame']) for r in saved] == list(range(len(saved)))
    settings_ok = sha256(src / 'settings.json') == sha256(dest / 'settings.json')
    v = dict(csv_rows=len(saved), image_frames=len(imgs), decoded_video_frames=n_vid,
             counts_match=len(saved) == len(imgs) == n_vid == len(seg), original_fields_identical=fields_ok,
             image_names_match_source_frames=names_ok, image_bytes_identical=bytes_ok,
             relative_index_and_time_correct=rel_ok, settings_identical=settings_ok)
    v['passed'] = all(v[k] for k in ('counts_match', 'original_fields_identical', 'image_names_match_source_frames',
                                     'image_bytes_identical', 'relative_index_and_time_correct', 'settings_identical'))
    return v


def trial_name(rows, ev):
    r = rows[ev['start_row']]
    return 'trial_' + datetime.fromtimestamp(float(r['t_camera']), JST).strftime('%Y%m%d_%H%M%S') + f"_{int(r['frame']):06d}"


def existing_index(size_dir):
    """Map (source, start_frame, end_frame) -> folder for every exported trial already present."""
    idx = {}
    for sj in size_dir.rglob('segment.json'):
        try:
            j = json.loads(sj.read_text(encoding='utf-8'))
            idx[(j['source']['recording'], j['source']['start_frame'], j['source']['end_frame'])] = sj.parent
        except Exception:
            idx[('?', str(sj), None)] = sj.parent
    return idx


# ---------------------------------------------------------------- plots
def plot_timeline(name, rows, events, out):
    t = np.array([fnum(r['t_camera']) for r in rows]); t = t - t[0]
    d = np.array([fnum(r.get(DIST)) for r in rows]); a = np.array([fnum(r.get(APER)) for r in rows])
    T = t[-1]; chunk = 40.0
    nrow = max(1, int(np.ceil(T / chunk)))
    fig, axs = plt.subplots(nrow, 1, figsize=(26, 3.0 * nrow), squeeze=False)
    for k, ax in enumerate(axs[:, 0]):
        x0, x1 = k * chunk, (k + 1) * chunk
        m = (t >= x0 - 0.5) & (t <= x1 + 0.5)
        ax.plot(t[m], d[m], color='#1f5fa8', lw=.8)
        ax2 = ax.twinx(); ax2.plot(t[m], a[m], color='#c0392b', lw=.8); ax2.set_ylim(0, max(100, np.nanmax(a) + 5))
        for e in events:
            s, en = t[e['start_row']], t[e['end_row']]
            if en < x0 or s > x1:
                continue
            col = '#f39c12' if e['review_flags'] else '#27ae60'
            ax.axvspan(s, en, color=col, alpha=.25)
            ax.axvline(t[e['onset_row']], color='k', lw=.6, ls=':')
            if e.get('closure_confirmed_row') is not None:
                ax.axvline(t[e['closure_confirmed_row']], color='purple', lw=.6, ls='--')
            ax.text(s, ax.get_ylim()[1] if False else np.nanmax(d) * 1.02, str(e['index']), fontsize=7)
        ax.set_xlim(x0, x1); ax.set_ylim(0, np.nanmax(d) * 1.1); ax.grid(alpha=.25)
        ax.set_ylabel('distance mm', color='#1f5fa8'); ax2.set_ylabel('aperture mm', color='#c0392b')
    axs[0, 0].set_title(f'{name}: green=qualified, orange=review_required; dotted=onset, dashed=closure confirmed', fontsize=10)
    axs[-1, 0].set_xlabel('time since recording start (s)')
    fig.tight_layout(); fig.savefig(out, dpi=55); plt.close(fig)


def contact_sheet(src, rows, events, out):
    if not events:
        return
    W, H = 160, 113
    sheet = np.full((len(events) * (H + 18), 4 * (W + 6) + 260, 3), 255, np.uint8)
    for k, e in enumerate(events):
        y = k * (H + 18)
        for c, key in enumerate(['start_row', 'peak_row', 'closure_confirmed_row', 'end_row']):
            idx = e.get(key)
            if idx is None:
                continue
            im = cv2.imdecode(np.fromfile(src / 'frames' / f"frame_{int(rows[idx]['frame']):06d}.jpg", np.uint8), 1)
            if im is None:
                continue
            sheet[y:y + H, c * (W + 6):c * (W + 6) + W] = cv2.resize(im, (W, H))
            cv2.putText(sheet, f"{key.split('_')[0]} f{rows[idx]['frame']}", (c * (W + 6), y + H + 13), 0, .38, (0, 0, 0), 1)
        txt = f"#{e['index']} {'REVIEW' if e['review_flags'] else 'OK'}"
        cv2.putText(sheet, txt, (4 * (W + 6) + 4, y + 20), 0, .5, (0, 120, 220) if e['review_flags'] else (0, 150, 0), 1)
    cv2.imencode('.jpg', sheet)[1].tofile(str(out))


def overlay(groups, out_png, title):
    fig, axs = plt.subplots(1, 2, figsize=(18, 6))
    for (tt, dd, aa, ok) in groups:
        col = '#2c7fb8' if ok else '#e67e22'
        axs[0].plot(tt, dd, color=col, lw=.7, alpha=.45)
        axs[1].plot(tt, aa, color=col, lw=.7, alpha=.45)
    axs[0].set(xlabel='Segment time (s, actual t_camera)', ylabel='Index MCP–object distance (mm)', title='Distance–time')
    axs[1].set(xlabel='Segment time (s, actual t_camera)', ylabel='Finger aperture (mm)', title='Aperture–time')
    for ax in axs:
        ax.grid(alpha=.25)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)


# ---------------------------------------------------------------- main
def process_recording(src, args):
    overlay_items = []
    print('==', src.name, flush=True)
    top_hash_before = {p.name: sha256(p) for p in src.iterdir() if p.is_file()}
    frames_before = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in (src / 'frames').iterdir())
    settings, fields, rows = load(src)
    aud = audit(src, settings, fields, rows, decode_video=not args.no_video_audit)
    size_cm = int(aud['size_check']['dirname_cm'])
    events, info = detect(rows)
    aud['detection'] = info
    for i, e in enumerate(events, 1):
        e['index'] = i
    plot_timeline(src.name, rows, events, REPORT_DIR / 'boundary_previews' / f'{src.name}.png')
    contact_sheet(src, rows, events, REPORT_DIR / 'contact_sheets' / f'{src.name}.jpg')
    dest_size = DEST_ROOT / str(size_cm)
    existing = existing_index(dest_size) if dest_size.exists() else {}
    rec_seg = []
    for e in events:
        name = trial_name(rows, e)
        review = bool(e['review_flags'])
        rel = (Path('review_required') / name) if review else Path(name)
        r0, r1 = rows[e['start_row']], rows[e['end_row']]
        fr = lambda key: (int(rows[e[key]]['frame']) if e.get(key) is not None else None)
        meta = dict(
            trial=name, status='review_required' if review else 'qualified', review_flags=e['review_flags'], notes=e['notes'],
            size_mm=size_cm * 10, object_id=settings.get('object_id'), color=settings.get('object_color'),
            source=dict(recording=src.name, path=str(src), start_row=e['start_row'], end_row=e['end_row'],
                        start_frame=int(r0['frame']), end_frame=int(r1['frame']),
                        start_t_camera=float(r0['t_camera']), end_t_camera=float(r1['t_camera']),
                        start_time_jst=jst(r0['t_camera']), end_time_jst=jst(r1['t_camera']),
                        settings_sha256=sha256(src / 'settings.json'), camera_csv_sha256=top_hash_before['camera.csv']),
            frames=e['end_row'] - e['start_row'] + 1, duration_s=float(r1['t_camera']) - float(r0['t_camera']),
            key_frames=dict(settle=fr('settle_row'), onset=fr('onset_row'), onset_distance=fr('onset_distance_row'),
                            onset_aperture=fr('onset_aperture_row'), aperture_peak=fr('peak_row'),
                            approach_crossing=fr('crossing_row'), closure_start=fr('closure_row'),
                            closure_confirmed=fr('closure_confirmed_row'), release_or_rise=fr('release_row'),
                            withdraw_crossing=fr('withdraw_row')),
            pre_action_frames=e['pre_action_frames'], hold_frames_after_closure=e.get('hold_frames'),
            crop_reason=dict(start=f"{e['pre_action_frames']} frames before motion onset (onset = earlier of distance drop >{P['far_onset_drop_mm']} mm below far baseline and aperture rise >{P['aperture_onset_mm']} mm above rest), never before previous withdrawal settled",
                             end=e['end_reason']),
            measurements=dict(far_baseline_mm=e['far_baseline_mm'], rest_aperture_mm=e['rest_aperture_mm'],
                              peak_aperture_mm=e['peak_aperture_mm'], plateau_aperture_mm=e.get('plateau_aperture_mm'),
                              near_floor_mm=e['near_floor_mm'], near_base_mm=e.get('near_base_mm')),
            distance_column=DIST, aperture_column=APER, unit='mm',
            mm_per_px=(settings.get('pixel_calibration') or {}).get('mm_per_px'),
            added_columns=['segment_frame', 'segment_elapsed_s'],
            processing='rows/JPEG bytes copied verbatim; no smoothing, interpolation, resampling or time stretching',
            algorithm=dict(script='Program/Segment_1224_Recordings.py', version=ALGO_VERSION, params=P),
            relative_folder=str(rel).replace('\\', '/'))
        key = (src.name, int(r0['frame']), int(r1['frame']))
        dest = dest_size / rel
        meta['export'] = 'dry_run'
        if not args.dry_run:
            if key in existing:
                v = verify_segment(src, fields, rows, e, existing[key])
                meta['export'] = 'already_present_verified' if v['passed'] else 'already_present_FAILED_verification'
                meta['validation'] = v
                meta['relative_folder'] = str(existing[key].relative_to(dest_size)).replace('\\', '/')
            else:
                clash = [k for k in existing if k[0] == src.name and k[1] is not None and not (k[2] < key[1] or k[1] > key[2])]
                other = (dest_size / name, dest_size / 'review_required' / name)
                if clash or any(o.exists() for o in other):
                    meta['export'] = 'skipped_conflict_with_existing_export'
                    meta['conflict_with'] = [str(existing[k]) for k in clash] + [str(o) for o in other if o.exists()]
                else:
                    export_segment(src, src / 'settings.json', fields, rows, e, dest, settings.get('fps', 30))
                    v = verify_segment(src, fields, rows, e, dest)
                    meta['validation'] = v
                    meta['export'] = 'exported' if v['passed'] else 'exported_FAILED_verification'
                    (dest / 'segment.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
        rec_seg.append(meta)
        if meta['status'] == 'qualified' or True:
            s, en = e['start_row'], e['end_row'] + 1
            tt = np.array([fnum(r['t_camera']) for r in rows[s:en]])
            dd = np.array([fnum(r[DIST]) if r['valid'] == '1' and r['index_mcp_distance_valid'] == '1' else np.nan for r in rows[s:en]])
            aa = np.array([fnum(r[APER]) if r['valid'] == '1' and r['index_mcp_distance_valid'] == '1' else np.nan for r in rows[s:en]])
            overlay_items.append((tt - tt[0], dd, aa, not e['review_flags']))
    # originals unchanged
    top_hash_after = {p.name: sha256(p) for p in src.iterdir() if p.is_file()}
    frames_after = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in (src / 'frames').iterdir())
    aud['source_unchanged'] = top_hash_before == top_hash_after and frames_before == frames_after
    aud['source_file_sha256'] = top_hash_before
    aud['segments'] = len(rec_seg)
    aud['qualified'] = sum(s['status'] == 'qualified' for s in rec_seg)
    aud['review_required'] = len(rec_seg) - aud['qualified']
    aud['rows_covered_by_segments'] = sum(s['frames'] for s in rec_seg)
    print(f"   rows {len(rows)} events {len(events)} qualified {aud['qualified']} review {aud['review_required']} issues {aud['issues']}", flush=True)
    return aud, rec_seg, size_cm, overlay_items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true', help='detect, audit and plot only; export nothing')
    ap.add_argument('--no-video-audit', action='store_true')
    ap.add_argument('--only', default=None, help='substring filter on recording name (debug)')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    t_start = time.time()
    sources = sorted(p for p in SRC_ROOT.iterdir() if p.is_dir() and DATE in p.name and p.name.startswith('TRIAL_'))
    if args.only:
        sources = [p for p in sources if args.only in p.name]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / 'boundary_previews').mkdir(exist_ok=True)
    (REPORT_DIR / 'contact_sheets').mkdir(exist_ok=True)
    recordings, segments, anomalies = [], [], []
    overlay_data = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for aud, rec_seg, size_cm, items in pool.map(process_recording, sources, [args] * len(sources)):
            recordings.append(aud)
            segments.extend(rec_seg)
            overlay_data.setdefault(size_cm, []).extend(items)
            for iss in aud['issues']:
                anomalies.append(dict(level='recording', recording=aud['source'], issue=iss))
    # cross checks: duplicates / overlaps
    names = [(s['size_mm'], s['trial']) for s in segments]
    dup = sorted({n for n in names if names.count(n) > 1})
    overlaps = []
    by_src = {}
    for s in segments:
        by_src.setdefault(s['source']['recording'], []).append(s)
    for rec, ss in by_src.items():
        ss = sorted(ss, key=lambda x: x['source']['start_frame'])
        for x, y in zip(ss, ss[1:]):
            if y['source']['start_frame'] <= x['source']['end_frame']:
                overlaps.append(dict(recording=rec, a=x['trial'], b=y['trial']))
    for s in segments:
        if s['status'] == 'review_required':
            anomalies.append(dict(level='segment', recording=s['source']['recording'], trial=s['trial'],
                                  frames=f"{s['source']['start_frame']}-{s['source']['end_frame']}", issue='; '.join(s['review_flags'])))
        if s['export'] not in ('exported', 'already_present_verified', 'dry_run'):
            anomalies.append(dict(level='export', trial=s['trial'], issue=s['export']))
    # overlays
    for size_cm, data in sorted(overlay_data.items()):
        q = [x for x in data if x[3]]
        overlay(q, REPORT_DIR / f'overlay_{size_cm * 10}mm_qualified.png', f'{size_cm * 10} mm | {len(q)} qualified segments | raw mm, actual timestamps')
        overlay(data, REPORT_DIR / f'overlay_{size_cm * 10}mm_all.png', f'{size_cm * 10} mm | all {len(data)} segments (blue qualified, orange review_required)')
    summary = {}
    for size_cm in (2, 3, 4):
        ss = [s for s in segments if s['size_mm'] == size_cm * 10]
        recs = [r for r in recordings if int(r['size_check']['dirname_cm']) == size_cm]
        flag_counts = {}
        for s in ss:
            for f in s['review_flags']:
                k = re.sub(r'[\d.]+', '#', f)
                flag_counts[k] = flag_counts.get(k, 0) + 1
        summary[f'{size_cm * 10}mm'] = dict(recordings=len(recs), segments=len(ss), qualified=sum(s['status'] == 'qualified' for s in ss),
                                            review_required=sum(s['status'] == 'review_required' for s in ss),
                                            review_reason_counts=dict(sorted(flag_counts.items(), key=lambda x: -x[1])),
                                            destination=str(DEST_ROOT / str(size_cm)))
    all_export_ok = all(s['export'] in ('exported', 'already_present_verified') for s in segments) if not args.dry_run else None
    report = dict(generated=datetime.now(JST).isoformat(timespec='seconds'), dry_run=args.dry_run, algorithm_version=ALGO_VERSION,
                  params=P, summary_by_size=summary, duplicate_trial_names=dup, overlapping_segments=overlaps,
                  all_exports_verified=all_export_ok, all_sources_unchanged=all(r['source_unchanged'] for r in recordings),
                  anomalies=anomalies, recordings=recordings, segments=segments,
                  figures=dict(overlays=str(REPORT_DIR), boundary_previews=str(REPORT_DIR / 'boundary_previews'),
                               contact_sheets=str(REPORT_DIR / 'contact_sheets')),
                  runtime_s=time.time() - t_start)
    out_json = REPORT_JSON if not args.dry_run else REPORT_DIR / f"dry_run_summary{'_' + args.only if args.only else ''}.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    if not args.dry_run:
        DEST_ROOT.mkdir(exist_ok=True)
        (DEST_ROOT / 'organization_manifest_20261224.json').write_text(json.dumps(dict(
            generated=report['generated'], script='Program/Segment_1224_Recordings.py', version=ALGO_VERSION,
            summary_by_size=summary, trials=[dict(trial=s['trial'], size_mm=s['size_mm'], status=s['status'],
                                                  folder=str(DEST_ROOT / str(s['size_mm'] // 10) / s['relative_folder']),
                                                  source=s['source']['recording'], start_frame=s['source']['start_frame'],
                                                  end_frame=s['source']['end_frame'], export=s['export']) for s in segments]),
            indent=2, ensure_ascii=False), encoding='utf-8')
        write_md(report)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print('duplicates', dup, 'overlaps', overlaps, 'exports verified', all_export_ok, 'sources unchanged', report['all_sources_unchanged'])


def write_md(r):
    L = ['# 1224 连续抓取数据分段与完整性检查', '', f"生成时间：{r['generated']}　脚本：`Program/Segment_1224_Recordings.py`（{r['algorithm_version']}）", '',
         '只做真实动作分段与数据完整性检查；未训练模型，未按R²/误差筛选；测量值、帧号、时间戳原样保留，未平滑/插值/拉伸。', '',
         '## 按尺寸汇总', '', '| 尺寸 | 录制段 | 分段数 | 合格 | 待检查 | 导出目录 |', '|---|---|---|---|---|---|']
    for k, v in r['summary_by_size'].items():
        L.append(f"| {k} | {v['recordings']} | {v['segments']} | {v['qualified']} | {v['review_required']} | `{v['destination']}` |")
    L += ['', '待检查原因计数（一个片段可有多个原因）：', '']
    for k, v in r['summary_by_size'].items():
        L.append(f"- **{k}**: " + ('; '.join(f'{a} ×{b}' for a, b in v['review_reason_counts'].items()) or '无'))
    L += ['', '## 校验', '', f"- 导出 CSV行数=图片数=解码视频帧数、原始字段逐值一致、JPEG字节一致：{'全部通过' if r['all_exports_verified'] else '存在失败，见异常清单'}",
          f"- 原始录制目录未改动（顶层文件SHA256、frames目录名/大小/mtime前后一致）：{'是' if r['all_sources_unchanged'] else '否'}",
          f"- 重名：{r['duplicate_trial_names'] or '无'}；同源重叠：{r['overlapping_segments'] or '无'}", '',
          '## 原始录制核对', '', '| 录制 | 行数 | 时长s | 实际Hz | 最大间隔s | 视频帧 | 图片 | 有效率 | 标定 | 物体边长mm | 分段 | 合格 | 待查 | 问题 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for a in r['recordings']:
        L.append(f"| {a['source'].replace('TRIAL_Color_', '')} | {a['rows']} | {a['duration_s']:.1f} | {a['actual_rate_hz']:.2f} | {a['dt_max_s']:.3f} | "
                 f"{a.get('video_decoded_frames')} | {a['image_count']} | {a['usable_rate']:.1%} | {a['calibration']['mm_per_px']} {'✓' if a['calibration']['ok'] else '✗'} | "
                 f"{a['size_check']['median_object_mask_edge_mm']:.1f} | {a['segments']} | {a['qualified']} | {a['review_required']} | {'; '.join(a['issues']) or '—'} |")
    L += ['', '## 异常清单（片段级）', '']
    for x in r['anomalies']:
        if x['level'] != 'recording':
            L.append(f"- {x.get('recording', '')} `{x.get('trial')}` 帧{x.get('frames', '')}: {x['issue']}")
    L += ['', '## 方法', '',
          '- 每段录制用 index MCP–物体距离（mm）的滞回阈值（近/远分位数区间的35%/65%）识别每次接近；不按固定秒数裁剪。',
          f"- 起点：动作开始帧 = 距离低于远端静止基线{P['far_onset_drop_mm']} mm 与开度高于静止开度{P['aperture_onset_mm']} mm 中较早者；向前保留至多{P['pre_frames']}帧静止段，但不早于上一动作撤手稳定点。",
          f"- 闭合：开度峰值后，首个连续{P['closure_win']}帧开度波动≤{P['closure_a_ptp']} mm、距离波动≤{P['closure_d_ptp']} mm、贴近物体且开度降到近端25分位+{P['closure_target_tol']} mm 内的位置。",
          f"- 终点：闭合确认后保留至多{P['hold_frames']}帧稳定平台；若开度重新张开（>平台+{P['release_a_mm']} mm 连续2帧）或距离持续回升（>近端基线+{P['release_d_mm']} mm 连续4帧且上升）更早出现，则在其前一帧截断。",
          '- 待检查：多次开合、接近中距离回升、距离突跳、检测丢失（连续>2帧或合计>3帧）、无闭合平台、平台过短、动作前静止不足/不静、边界不确定等。待检查片段导出到各尺寸目录的 `review_required/`，未删除。',
          '- 导出命名 `trial_YYYYMMDD_HHMMSS_<起始原始帧号>`（JST），与 Review.py 识别规则兼容；`Review.py` 可直接指向 `Data\\1221_Li\\<n>` 或其 `review_required` 子目录。',
          '', '## 图', '', f"- 叠加图：`{r['figures']['overlays']}\\overlay_*mm_qualified.png`、`overlay_*mm_all.png`",
          f"- 裁剪边界预览（整段时间轴，绿=合格，橙=待检查）：`{r['figures']['boundary_previews']}`",
          f"- 起点/峰值/闭合/终点帧图：`{r['figures']['contact_sheets']}`"]
    REPORT_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
