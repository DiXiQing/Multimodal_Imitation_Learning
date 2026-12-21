"""Trim the 174 real-time trials recorded on 2026-12-21 (Yang, three-model live session).

Keeps N rest frames before motion onset and N frames of the stable closure plateau (--keep N, default 15).
N=15 goes to <session>_trimmed, any other N to <session>_trimmedN, with separate reports.
Other N reuse the review decision of the 15-frame version; only the kept frame count changes.
The source session is read only (hashed before and after). CSV strings are copied verbatim, including
the live predictions; only trim_frame and trim_elapsed_s are added. No training, no R^2 screening.

Usage:
  python Program/Trim_Realtime_20261221.py --dry-run   # detect + preview plots only
  python Program/Trim_Realtime_20261221.py             # export (incremental, never overwrites)
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'Program' / '.mplconfig'))
import argparse, csv, hashlib, json, shutil, time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SESSION = 'three_model_live_20261221_141058_995563'
SRC = ROOT / 'Data' / 'Yang_Realtime' / SESSION
DEST = SRC.with_name(SESSION + '_trimmed')
REPORT = ROOT / 'Report'
PLOTS = REPORT / 'Trim_Realtime_20261221'
VIDEOS = ('raw_video.mp4', 'annotated_video.mp4', 'synchronized_demo.mp4')
MODELS = (('Function', 'predicted_function_mm'), ('MLP 5f', 'predicted_mlp_mm'), ('LSTM Full', 'predicted_lstm_mm'))
DIST, APER = 'index_mcp_object_distance_mm', 'finger_width_mm'
WORKERS = 6
VERSION = 'rt1221-v1'

P = dict(  # mm or frames
    pre_frames=15, plateau_frames=15, min_pre_frames=6, min_plateau_frames=5,
    hysteresis_low=0.35, hysteresis_high=0.65,
    far_onset_drop_mm=5.0, onset_noise_mm=1.5, aperture_onset_mm=4.0, max_aperture_lead_frames=15,
    pause_frames=5, pause_mm=1.5, pause_zone_mm=30.0,
    pre_quiet_d_mm=10.0, pre_quiet_a_mm=6.0,
    closure_win=5, closure_a_ptp=3.0, closure_d_ptp=4.0, closure_near_mm=12.0,
    closure_target_tol=3.0, closure_min_drop=8.0,
    release_a_mm=6.0, release_d_mm=6.0, rise_start_mm=1.5,
    rerise_mm=15.0, jump_mm=54.0, max_gap_s=0.1, max_approach_frames=90,
    max_missing_run=2, max_missing_total=3, aperture_spike_mm=10.0,
)


def configure(keep):
    """Set kept frame count and output paths; also run in every worker process."""
    global DEST, PLOTS, REPORT_NAME
    tag = '' if keep == 15 else f'_{keep}f'
    DEST = SRC.with_name(SESSION + '_trimmed' + ('' if keep == 15 else str(keep)))
    PLOTS = REPORT / f'Trim_Realtime_20261221{tag}'
    REPORT_NAME = f'Trim_Realtime_20261221{tag}_Summary'
    P['pre_frames'] = P['plateau_frames'] = keep


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def runs(mask):
    e = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(e == 1).tolist(), (np.flatnonzero(e == -1) - 1).tolist()))


def read_csv(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def decode_count(p):
    cap = cv2.VideoCapture(str(p)); n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


# ------------------------------------------------------------ boundary detection
def detect(rows):
    n = len(rows)
    col = lambda k: np.array([fnum(r[k]) for r in rows])
    d, a, t = col(DIST), col(APER), col('t_camera')
    ok = np.array([r['valid'] == 'True' for r in rows]) & np.isfinite(d) & np.isfinite(a)
    d, a = np.where(ok, d, np.nan), np.where(ok, a, np.nan)
    flags, notes = [], []
    near, far = np.nanpercentile(d, 5), np.nanpercentile(d, 95)
    lo, hi = near + P['hysteresis_low'] * (far - near), near + P['hysteresis_high'] * (far - near)
    state, downs, ups = None, [], []
    for i in np.flatnonzero(ok):
        if state is None:
            state = 'near' if d[i] < lo else 'far'
        elif state == 'far' and d[i] < lo:
            state = 'near'; downs.append(int(i))
        elif state == 'near' and d[i] > hi:
            state = 'far'; ups.append(int(i))
    if not downs:
        return dict(start=0, end=n - 1, flags=['no approach found; full length kept'], notes=[], end_reason='full length')
    if len(downs) > 1:
        flags.append(f'{len(downs)} separate approaches in one trial; only the first is exported')
    c = downs[0]
    nxt = next((u for u in ups if u > c), n)            # withdrawal crossing or end of recording

    # onset: earlier of distance drop and aperture opening, traced back to where the motion starts
    base_d = float(np.nanmedian(d[:max(5, c // 3)]))
    onset_d = max([i for i in range(c) if ok[i] and d[i] >= base_d - P['far_onset_drop_mm']], default=-1) + 1
    while onset_d > 1 and ok[onset_d - 1] and d[onset_d - 1] < base_d - P['onset_noise_mm']:
        onset_d -= 1
    floor = float(np.nanmin(d[c:nxt]))
    reach = next(i for i in range(c, nxt) if ok[i] and d[i] <= floor + P['closure_near_mm'])
    peak = int(np.nanargmax(a[:min(reach + 6, nxt)]))
    base_a = float(np.nanmedian(a[:max(5, min(onset_d, peak))]))
    onset_a = max([i for i in range(peak) if ok[i] and a[i] <= base_a + P['aperture_onset_mm']], default=-1) + 1
    onset = min(onset_d, onset_a)
    start = max(0, onset - P['pre_frames'])
    pre = onset - start
    if onset_d - onset_a > P['max_aperture_lead_frames']:
        flags.append(f'aperture opens {onset_d - onset_a} frames before the approach; onset uncertain')
    if pre < P['min_pre_frames']:
        flags.append(f'only {pre} rest frames before onset')
    elif pre < P['pre_frames']:
        notes.append(f'only {pre} rest frames were recorded before onset; all kept')
    if pre and (np.nanmax(d[start:onset]) - np.nanmin(d[start:onset]) > P['pre_quiet_d_mm']
                or np.nanmax(a[start:onset]) - np.nanmin(a[start:onset]) > P['pre_quiet_a_mm']):
        flags.append('hand not at rest before onset')

    # a small early movement followed by a pause makes the onset ambiguous
    still = np.zeros(n, bool); still[1:-1] = np.abs(d[2:] - d[:-2]) < P['pause_mm']
    zone = still[onset:c] & (d[onset:c] > base_d - P['pause_zone_mm'])
    pause = max((e - b + 1 for b, e in runs(zone)), default=0)
    if pause >= P['pause_frames']:
        flags.append(f'small movement at frame {onset}, then the hand pauses {pause} frames before the approach; onset uncertain')

    # closure: first stable window near the object after the aperture peak
    W, closure = P['closure_win'], None
    near_a = a[peak:nxt][d[peak:nxt] <= floor + P['closure_near_mm']]
    target = float(np.nanpercentile(near_a, 25)) if np.isfinite(near_a).any() else np.nan
    for i in range(peak + 1, nxt - W + 1):
        w = slice(i, i + W)
        if ok[w].all() and np.ptp(a[w]) <= P['closure_a_ptp'] and np.ptp(d[w]) <= P['closure_d_ptp'] \
                and d[w].max() <= floor + P['closure_near_mm'] and a[i] <= a[peak] - P['closure_min_drop'] \
                and a[w].max() <= target + P['closure_target_tol']:
            closure = i
            break
    release = None
    if closure is None:
        flags.append('no stable closure plateau; end boundary is a placeholder')
        end = max(i for i in range(c, nxt) if ok[i] and d[i] <= floor + P['release_d_mm'])
        reason = 'no closure plateau; cut at the last near frame before the distance rises'
    else:
        conf = closure + W - 1
        plat, near_d = float(np.median(a[closure:conf + 1])), float(np.median(d[closure:conf + 1]))
        ra = next((j for j in range(conf + 1, n - 1) if a[j] > plat + P['release_a_mm'] and a[j + 1] > plat + P['release_a_mm']), None)
        rd = next((j for j in range(conf + 1, n - 3) if np.all(d[j:j + 4] > near_d + P['release_d_mm']) and d[j + 3] > d[j]), None)
        # trace each rise back to its first frame; ordinary fluctuation never reaches the thresholds above
        while ra is not None and ra - 1 > conf and a[ra - 1] < a[ra] and a[ra - 1] > plat + P['rise_start_mm']:
            ra -= 1
        while rd is not None and rd - 1 > conf and d[rd - 1] < d[rd] and d[rd - 1] > near_d + P['rise_start_mm']:
            rd -= 1
        release = min((x for x in (ra, rd) if x is not None), default=None)
        end = closure + P['plateau_frames'] - 1
        reason = f"{P['plateau_frames']} plateau frames kept from closure"
        if release is not None and release <= end:
            end = release - 1
            reason = ('aperture re-opens' if release == ra else 'distance rises') + f' at frame {release}; cut just before'
        elif end > n - 1:
            end, reason = n - 1, f"recording ends before {P['plateau_frames']} plateau frames"
        kept = end - closure + 1
        if kept < P['min_plateau_frames']:
            flags.append(f'closure plateau only {kept} frames')
        elif kept < P['plateau_frames']:
            notes.append(f'closure plateau has {kept} frames ({reason})')
        thr = plat + 0.5 * (a[peak] - plat)
        high = runs(np.nan_to_num(a[onset:closure + 1], nan=-1) > thr)
        for (_, e1), (s2, _) in zip(high, high[1:]):
            gap = a[onset + e1 + 1:onset + s2]
            if np.isfinite(gap).any() and np.nanmin(gap) < plat + 3:
                flags.append('hand closes and re-opens before the final closure (repeated grasp)')
                break
        if closure - onset > P['max_approach_frames']:
            flags.append(f'onset to closure takes {closure - onset} frames; boundary uncertain')

    s = slice(start, end + 1)
    miss = runs(~ok[s]); total = int((~ok[s]).sum())
    if total:
        longest = max(e - b + 1 for b, e in miss)
        msg = f'{total} invalid frame(s), longest run {longest}'
        (flags if longest > P['max_missing_run'] or total > P['max_missing_total'] else notes).append('detection lost: ' + msg)
    idx = np.flatnonzero(ok[s]) + start
    step = np.abs(np.diff(d[idx])) / np.diff(idx)
    if step.size and step.max() > P['jump_mm']:
        flags.append(f'distance jump {step.max():.1f} mm/frame')
    x = a[s]
    l, r = x[1:-1] - x[:-2], x[1:-1] - x[2:]
    spike = np.where(np.sign(l) == np.sign(r), np.fmin(np.abs(l), np.abs(r)), 0)
    if np.nanmax(spike) > P['aperture_spike_mm']:
        flags.append(f'one-frame aperture spike {np.nanmax(spike):.1f} mm')
    if np.diff(t[s]).max() > P['max_gap_s']:
        flags.append(f'timestamp gap {np.diff(t[s]).max():.3f} s')
    dd = d[onset:(closure if closure is not None else end) + 1]
    rr = np.nanmax(dd - np.fmin.accumulate(np.where(np.isfinite(dd), dd, np.inf)))
    if rr > P['rerise_mm']:
        flags.append(f'distance rises {rr:.1f} mm during the approach')
    return dict(start=start, end=end, onset=onset, onset_distance=onset_d, onset_aperture=onset_a, peak=peak,
                closure=closure, release=release, pre_frames=pre,
                plateau_frames=None if closure is None else end - closure + 1,
                start_reason=f'{pre} rest frames before onset (frame {onset})', end_reason=reason, flags=flags, notes=notes)


# ------------------------------------------------------------ metrics
def metrics(pairs):
    y, p = pairs
    e = p - y
    sst = float(((y - y.mean()) ** 2).sum()) if len(y) else 0
    return dict(frames=len(y), mae=float(np.abs(e).mean()) if len(y) else np.nan,
                rmse=float(np.sqrt((e ** 2).mean())) if len(y) else np.nan,
                r2=1 - float((e ** 2).sum()) / sst if sst > 0 else np.nan)


def pairs(rows, key):
    r = [q for q in rows if q['common_valid'] == 'True']
    return np.array([fnum(q[APER]) for q in r]), np.array([fnum(q[key]) for q in r])


# ------------------------------------------------------------ export
def cut_video(src, dst, b, e):
    cap = cv2.VideoCapture(str(src))
    fps, size = cap.get(cv2.CAP_PROP_FPS), (int(cap.get(3)), int(cap.get(4)))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not out.isOpened():
        raise RuntimeError(f'cannot write {dst}')
    i = 0
    while i <= e:
        good, im = cap.read()
        if not good:
            break
        if i >= b:
            out.write(im)
        i += 1
    out.release(); cap.release()


def alignment(src, dst, b, mid):
    """Offset (-2..2) whose source frame best matches the exported frame at source index mid; 0 = aligned."""
    def grab(p, want):
        cap = cv2.VideoCapture(str(p)); got = {}
        for i in range(max(want) + 1):
            good, im = cap.read()
            if not good:
                break
            if i in want:
                got[i] = im.astype(np.int16)
        cap.release()
        return got
    ref = grab(dst, {mid - b})[mid - b]
    cand = grab(src, set(range(mid - 2, mid + 3)))
    return min(cand, key=lambda i: np.abs(cand[i] - ref).mean()) - mid


def write_dicts(p, rows):
    with open(p, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def verify(src, dst, fields, rows, ev):
    seg = rows[ev['start']:ev['end'] + 1]
    _, saved = read_csv(dst / 'predictions.csv')
    counts = {v: decode_count(dst / v) for v in VIDEOS}
    mid = min(max((ev.get('onset', ev['start']) + ev.get('peak', ev['end'])) // 2, ev['start'] + 2), ev['end'] - 2)
    offs = {v: int(alignment(src / v, dst / v, ev['start'], mid)) for v in VIDEOS}
    t = np.array([float(r['t_camera']) for r in saved])
    res = dict(csv_rows=len(saved), video_frames=counts, video_alignment_offset=offs,
               counts_match=len(saved) == len(seg) and all(v == len(seg) for v in counts.values()),
               values_identical=len(saved) == len(seg) and all(all(x[k] == y[k] for k in fields) for x, y in zip(seg, saved)),
               trim_columns_correct=[int(r['trim_frame']) for r in saved] == list(range(len(saved)))
               and bool(np.allclose([float(r['trim_elapsed_s']) for r in saved], t - t[0], atol=1e-6)),
               settings_identical=sha(src / 'settings.json') == sha(dst / 'settings.json'),
               videos_aligned=all(v == 0 for v in offs.values()))
    res['passed'] = all(res[k] for k in ('counts_match', 'values_identical', 'trim_columns_correct', 'settings_identical', 'videos_aligned'))
    return res


def process(src, dry):
    cv2.setNumThreads(1)
    fields, rows = read_csv(src / 'predictions.csv')
    settings = json.loads((src / 'settings.json').read_text(encoding='utf-8-sig'))
    size = int(settings['size_cm'])
    ev = detect(rows)
    keep = P['pre_frames']
    if keep != 15:                          # same trials stay in review as in the 15-frame version
        P['pre_frames'] = P['plateau_frames'] = 15
        ref = detect(rows)
        P['pre_frames'] = P['plateau_frames'] = keep
        assert all(ref.get(k) == ev.get(k) for k in ('onset', 'closure', 'release')), src.name
        ev['flags'] = ref['flags']
    t = np.array([fnum(r['t_camera']) for r in rows])
    valid = np.array([r['valid'] == 'True' for r in rows])
    src_counts = {v: decode_count(src / v) for v in VIDEOS}
    audit = dict(csv_rows=len(rows), video_frames=src_counts, counts_match=all(v == len(rows) for v in src_counts.values()),
                 time_increasing=bool((np.diff(t) > 0).all()), max_dt_s=float(np.diff(t).max()), valid_rate=float(valid.mean()))
    if not audit['counts_match']:
        ev['flags'].append(f'source video frames {src_counts} differ from {len(rows)} CSV rows')
    if not audit['time_increasing']:
        ev['flags'].append('source timestamps not increasing')
    status = 'review_required' if ev['flags'] else 'qualified'
    seg = rows[ev['start']:ev['end'] + 1]
    rel = Path(str(size)) / ('review_required' if ev['flags'] else '') / src.name
    out = dict(trial=src.name, size_cm=size, object_color=settings.get('object_color'),
               recording_settings_object_id=settings['recording_settings'].get('object_id'), status=status, review_flags=ev['flags'],
               notes=ev['notes'], source_audit=audit, folder=rel.as_posix(),
               source=dict(path=str(src), start_frame=ev['start'], end_frame=ev['end'],
                           start_t_camera=float(t[ev['start']]), end_t_camera=float(t[ev['end']]),
                           start_elapsed_s=fnum(rows[ev['start']]['elapsed_s']), end_elapsed_s=fnum(rows[ev['end']]['elapsed_s']),
                           predictions_csv_sha256=sha(src / 'predictions.csv')),
               frames=len(seg), original_frames=len(rows), removed_head=ev['start'], removed_tail=len(rows) - 1 - ev['end'],
               key_frames={k: ev.get(k) for k in ('onset', 'onset_distance', 'onset_aperture', 'peak', 'closure', 'release')},
               rest_frames=ev.get('pre_frames'), plateau_frames=ev.get('plateau_frames'),
               crop_reason=dict(start=ev.get('start_reason'), end=ev['end_reason']),
               processing='CSV values copied verbatim incl. live predictions; videos re-encoded (mp4v) at source fps; '
                          'synchronized_demo chart shows the history since the original first frame',
               algorithm=dict(script='Program/Trim_Realtime_20261221.py', version=VERSION, params=P))
    out['_rows'], out['_seg'] = rows, seg
    out['metrics'] = {m: dict(before=metrics(pairs(rows, k)), after=metrics(pairs(seg, k))) for m, k in MODELS}
    if dry:
        return out
    dst = DEST / rel
    others = [p for p in (DEST / str(size) / src.name, DEST / str(size) / 'review_required' / src.name) if p.exists() and p != dst]
    if others:
        out['export'] = f'conflict: already exported as {others[0]}; nothing written'
        return out
    if dst.exists():
        old = json.loads((dst / 'segment.json').read_text(encoding='utf-8'))
        if (old['source']['start_frame'], old['source']['end_frame']) != (ev['start'], ev['end']):
            out['export'] = 'conflict: existing folder has other boundaries; nothing written'
            return out
        out['export'] = 'already present'
        out['validation'] = verify(src, dst, fields, rows, ev)
        return out
    tmp = DEST / '_partial' / src.name
    if tmp.exists():
        shutil.rmtree(tmp)                 # leftover of an interrupted run of this script
    tmp.mkdir(parents=True)
    t0 = float(seg[0]['t_camera'])
    write_dicts(tmp / 'predictions.csv', [dict(r, trim_frame=i, trim_elapsed_s=repr(float(r['t_camera']) - t0)) for i, r in enumerate(seg)])
    shutil.copy2(src / 'settings.json', tmp / 'settings.json')
    for v in VIDEOS:
        cut_video(src / v, tmp / v, ev['start'], ev['end'])
    write_dicts(tmp / 'metrics_common_frames.csv', [dict(model=m, **out['metrics'][m]['after']) for m, _ in MODELS])
    out['validation'] = verify(src, tmp, fields, rows, ev)
    out['export'] = 'exported'
    (tmp / 'segment.json').write_text(json.dumps({k: v for k, v in out.items() if k[0] != '_'}, ensure_ascii=False, indent=2), encoding='utf-8')
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(20):               # Windows may briefly lock freshly written files
        try:
            tmp.rename(dst); break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.5)
    return out


# ------------------------------------------------------------ plots
def series(rows, key):
    return np.array([fnum(r[key]) for r in rows])


def boundary_page(items, path):
    fig, axs = plt.subplots(10, 6, figsize=(26, 28))
    for ax in axs.flat[len(items):]:
        ax.axis('off')
    for ax, o in zip(axs.flat, items):
        s, k = o['source'], o['key_frames']
        ax.plot(series(o['_rows'], DIST), color='#1f5fa8', lw=1); ax.set_ylim(0, 400); ax.grid(alpha=.25)
        b = ax.twinx(); b.plot(series(o['_rows'], APER), color='#c0392b', lw=1); b.set_ylim(0, 110)
        ax.axvspan(s['start_frame'], s['end_frame'], color='#f39c12' if o['review_flags'] else '#27ae60', alpha=.22)
        for f, ls in ((k['onset'], ':'), (k['closure'], '--')):
            if f is not None:
                ax.axvline(f, color='k', lw=.8, ls=ls)
        ax.set_title(f"{o['size_cm']}cm {o['trial'][15:21]}  {s['start_frame']}-{s['end_frame']} of {o['original_frames']}"
                     + (' REVIEW' if o['review_flags'] else ''), fontsize=9)
    fig.suptitle('blue = distance (mm, left), red = aperture (mm, right); shaded = kept; dotted = onset, dashed = closure', y=.999)
    fig.tight_layout(); fig.savefig(path, dpi=62); plt.close(fig)


def overlay(outs, path):
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey='row')
    for j, sz in enumerate((2, 3, 4)):
        sel = [o for o in outs if o['size_cm'] == sz and o['status'] == 'qualified']
        for o in sel:
            t = series(o['_seg'], 't_camera'); t = t - t[0]
            axs[0, j].plot(t, series(o['_seg'], DIST), color='#1f5fa8', lw=.8, alpha=.35)
            axs[1, j].plot(t, series(o['_seg'], APER), color='#c0392b', lw=.8, alpha=.35)
        axs[0, j].set_title(f'{sz * 10} mm, {len(sel)} qualified trials'); axs[1, j].set_xlabel('time since trimmed start (s)')
        for ax in axs[:, j]:
            ax.grid(alpha=.25)
    axs[0, 0].set_ylim(0, 400); axs[1, 0].set_ylim(0, 90)
    axs[0, 0].set_ylabel('MCP-object distance (mm)'); axs[1, 0].set_ylabel('aperture (mm)')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ------------------------------------------------------------ main
def pooled(outs, part, sz=None):
    res = []
    for m, k in MODELS:
        ps = [pairs(o[part], k) for o in outs if sz in (None, o['size_cm'])]
        res.append(dict(model=m, trials=len(ps), **metrics(tuple(np.concatenate(x) for x in zip(*ps)))))
    return res


def manifest():
    return {p.relative_to(SRC).as_posix(): sha(p) for p in sorted(SRC.rglob('*')) if p.is_file()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--keep', type=int, default=15)
    args = ap.parse_args(); dry = args.dry_run; configure(args.keep)
    cv2.setNumThreads(1); t0 = time.time()
    PLOTS.mkdir(parents=True, exist_ok=True)
    before = None if dry else manifest()
    trials = sorted(p for p in SRC.iterdir() if p.is_dir())
    with ProcessPoolExecutor(WORKERS, initializer=configure, initargs=(args.keep,)) as ex:
        outs = list(ex.map(process, trials, [dry] * len(trials), chunksize=4))
    outs.sort(key=lambda o: (o['size_cm'], o['trial']))
    counts = {sz: {s: sum(o['size_cm'] == sz and o['status'] == s for o in outs) for s in ('qualified', 'review_required')} for sz in (2, 3, 4)}
    print(counts)
    for o in outs:
        if o['review_flags'] or o['notes']:
            print(o['status'][:6], o['size_cm'], o['trial'], o['source']['start_frame'], o['source']['end_frame'], o['review_flags'], o['notes'])
    t1 = time.time()
    with ProcessPoolExecutor(4, initializer=configure, initargs=(args.keep,)) as ex:
        jobs = [ex.submit(boundary_page, outs[i:i + 60], PLOTS / f'boundaries_{i // 60 + 1}.png') for i in range(0, len(outs), 60)]
        jobs.append(ex.submit(overlay, outs, PLOTS / 'overlay_by_size.png'))
        [j.result() for j in jobs]
    print(f'process {t1 - t0:.1f}s, plots {time.time() - t1:.1f}s')
    good = [o for o in outs if o['status'] == 'qualified']
    comp = []
    for scope, sel in (('qualified', good), ('all', outs)):
        for sz in (None, 2, 3, 4):
            for x, y in zip(pooled(sel, '_rows', sz), pooled(sel, '_seg', sz)):
                comp.append(dict(scope=scope, size_cm=sz or 'all', model=x['model'], trials=x['trials'], frames_before=x['frames'], frames_after=y['frames'],
                                 mae_before=x['mae'], mae_after=y['mae'], rmse_before=x['rmse'], rmse_after=y['rmse'], r2_before=x['r2'], r2_after=y['r2']))
    for r in comp:
        if r['size_cm'] == 'all':
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    if dry:
        return
    # recomputed full-length metrics must reproduce the original per-trial and overall files
    _, orig = read_csv(SRC / 'trial_metrics.csv')
    byname = {o['trial']: o for o in outs}
    repro = max(abs(fnum(r[k]) - byname[r['trial']]['metrics'][r['model']]['before'][k]) for r in orig for k in ('mae', 'rmse', 'r2'))
    write = lambda name, rows: write_dicts(DEST / name, rows)      # summaries are regenerated on every run
    write('trial_metrics.csv', [dict(trial=o['trial'], size_cm=o['size_cm'], status=o['status'], model=m, **o['metrics'][m]['after'],
                                     **{k + '_original': v for k, v in o['metrics'][m]['before'].items()}) for o in outs for m, _ in MODELS])
    write('overall_metrics.csv', pooled(good, '_seg'))
    write('metrics_before_after.csv', comp)
    if (DEST / '_partial').exists() and not any((DEST / '_partial').iterdir()):
        (DEST / '_partial').rmdir()
    after = manifest()
    summary = dict(source=str(SRC), destination=str(DEST), params=P, version=VERSION, counts=counts,
                   source_unchanged=before == after, source_files_hashed=len(after), max_metric_reproduction_error=repro,
                   validation_passed=sum(bool(o.get('validation', {}).get('passed')) for o in outs),
                   exports={s: sum(o['export'] == s for o in outs) for s in {o['export'] for o in outs}},
                   metadata_mismatch=dict(note='recording_settings.object_id is blue_3cm in every trial; top-level size_cm was used',
                                          trials_where_it_differs=sum(f"{o['size_cm']}cm" not in str(o['recording_settings_object_id']) for o in outs)),
                   metrics_before_after=comp, trials=[{k: v for k, v in o.items() if k[0] != '_'} for o in outs])
    (REPORT / f'{REPORT_NAME}.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_md(summary, outs)
    print({k: summary[k] for k in ('source_unchanged', 'source_files_hashed', 'max_metric_reproduction_error', 'validation_passed', 'exports', 'metadata_mismatch')})
    for o in outs:
        if not o.get('validation', {}).get('passed'):
            print('NOT PASSED', o['trial'], o['export'], o.get('validation'))


def write_md(s, outs):
    L = ['# 实时实验数据精细裁剪报告（2026-12-21）', '', f"- 原始目录（只读）：`{s['source']}`", f"- 导出目录：`{s['destination']}`",
         f"- 原始目录全部 {s['source_files_hashed']} 个文件前后哈希一致：{s['source_unchanged']}", f"- 导出校验通过：{s['validation_passed']} / {len(outs)}", '',
         '## 规则', '', f"- 起点：距离开始下降或开度开始张开（取较早者），之前保留{P['pre_frames']}帧静止。",
         f"- 终点：从抓取闭合后开度和距离都稳定的第一帧算起，保留{P['plateau_frames']}帧；若更早重新张开或距离持续回升，在回升第一帧之前截断。",
         '- 原始值和实时预测值原样保留，只增加 `trim_frame`、`trim_elapsed_s`。视频重新编码（mp4v），帧率不变。',
         '- `synchronized_demo.mp4` 右侧曲线是录制时画好的，仍从原始第一帧画起，时间标签也是原始时间。', '',
         '## 数量', '', '| 尺寸 | 合格 | 待检查 |', '|---|---|---|']
    L += [f"| {sz * 10} mm | {c['qualified']} | {c['review_required']} |" for sz, c in s['counts'].items()]
    L += ['', '## 待检查', '', '| trial | 尺寸 | 保留帧 / 原始帧数 | 原因 |', '|---|---|---|---|']
    L += [f"| {o['trial']} | {o['size_cm'] * 10} mm | {o['source']['start_frame']}–{o['source']['end_frame']} / {o['original_frames']} | {'; '.join(o['review_flags'])} |"
          for o in outs if o['review_flags']]
    L += ['', '## 合格但有备注', ''] + [f"- {o['trial']}（{o['size_cm'] * 10} mm）：{'; '.join(o['notes'])}" for o in outs if o['notes'] and not o['review_flags']]
    L += ['', '## 裁剪前后指标（所有 common_valid 帧合并计算）', '', '| 范围 | 尺寸 | 模型 | trial | 帧数 前→后 | MAE 前→后 | RMSE 前→后 | R² 前→后 |', '|---|---|---|---|---|---|---|---|']
    L += [f"| {'合格' if r['scope'] == 'qualified' else '全部174段'} | {r['size_cm']} | {r['model']} | {r['trials']} | {r['frames_before']}→{r['frames_after']} | "
          f"{r['mae_before']:.3f}→{r['mae_after']:.3f} | {r['rmse_before']:.3f}→{r['rmse_after']:.3f} | {r['r2_before']:.4f}→{r['r2_after']:.4f} |" for r in s['metrics_before_after']]
    ref = SRC.with_name(SESSION + '_trimmed') / 'metrics_before_after.csv'
    if P['pre_frames'] != 15 and ref.exists():
        old = {(r['scope'], r['size_cm'], r['model']): r for r in read_csv(ref)[1]}
        L += ['', f"## 原始全长 / 前后15帧 / 前后{P['pre_frames']}帧（合格数据）", '', '| 尺寸 | 模型 | 帧数 | MAE | RMSE | R² |', '|---|---|---|---|---|---|']
        for r in s['metrics_before_after']:
            if r['scope'] == 'qualified':
                o = old[r['scope'], str(r['size_cm']), r['model']]
                assert int(o['trials']) == r['trials'] and int(o['frames_before']) == r['frames_before']
                L.append(f"| {r['size_cm']} | {r['model']} | {r['frames_before']} / {o['frames_after']} / {r['frames_after']} | " + ' | '.join(
                    f"{r[k + '_before']:.3f} / {float(o[k + '_after']):.3f} / {r[k + '_after']:.3f}" for k in ('mae', 'rmse', 'r2')) + ' |')
    L += ['', '## 元数据不一致', '', f"每个 trial 的 `recording_settings.object_id` 都是 blue_3cm，与顶层 `size_cm` 不符的有 {s['metadata_mismatch']['trials_where_it_differs']} 段。"
          '本次按顶层 `size_cm` 分尺寸，settings.json 未修改。', '', '## 图', '',
          f'- 裁剪边界：`Report/{PLOTS.name}/boundaries_1..3.png`', f'- 按尺寸叠加：`Report/{PLOTS.name}/overlay_by_size.png`', '']
    (REPORT / f'{REPORT_NAME}.md').write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    main()
