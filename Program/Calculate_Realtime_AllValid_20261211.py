"""Real-time metrics over ALL valid live trials (no performance-based selection).

Read-only with respect to existing data: every input file is only read; all
outputs go to a new folder Report/Realtime_AllValid_<timestamp>/.

Rules
- Only live predictions (predicted_function_mm / predicted_mlp_mm /
  predicted_lstm_mm) are used. Replay columns are never used.
- A trial is included if it has >= MIN_FRAMES common valid frames
  (common_valid == True and all three predictions and the measured aperture
  finite). No selection by model performance.
- Per-trial RMSE / R^2 on common valid frames; NRMSE = RMSE / range of the
  measured aperture over all common frames of the included trials of that
  participant (or P1 model-version group) * 100.
- Participant summary: mean +- sample SD over trials. Three-participant summary:
  mean +- sample SD of participant means.

Sources
- P1 (1101_D): Data/1101_D/Realtime/** (cropped grasp segments) and
  Data/1101_D/Realtime_New/** (12/07 sessions, not cropped). Model version is
  taken from the raw session folder (New/Result/RealTime_Joint_Three_Models_*/
  <session>/model_sources.json) that contains the same trial; cropped copies are
  checked to be exact row subsets of that raw trial.
- P2 (1115_Song): Data/1115_Song/Realtime/** excluding backup/crop_history
  (older crop versions of the same trials).
- P3 (1118_ferina): the 183 trials of the formal session
  Data/Ferina_Realtime/three_model_live_20261203_143434_370846, cropped with the
  boundaries in Data/1118_ferina/RealTime/three_model_live_..._cropped183/
  crop_manifest.json (raw originals; the time-stretched copies made on 12/04
  are not used).
"""
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
MIN_FRAMES = 5
MODELS = ('function', 'mlp', 'lstm')
PRED = {'function': 'predicted_function_mm', 'mlp': 'predicted_mlp_mm', 'lstm': 'predicted_lstm_mm'}
TIME = {'detection': 'detection_ms', 'function': 'function_ms', 'mlp': 'mlp_5f_ms',
        'lstm': 'lstm_full_ms', 'inference': 'inference_ms'}


def read_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def num(rows, key):
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        try:
            out[i] = float(r.get(key, 'nan'))
        except (TypeError, ValueError):
            pass
    return out


def truthy(rows, key):
    return np.array([str(r.get(key, '')).strip().lower() in ('true', '1') for r in rows])


def trial_record(rows):
    y = num(rows, 'finger_width_mm')
    p = {m: num(rows, PRED[m]) for m in MODELS}
    mask = truthy(rows, 'common_valid') & np.isfinite(y)
    for m in MODELS:
        mask &= np.isfinite(p[m])
    rec = dict(frames=len(rows), common=int(mask.sum()), y=y[mask], pred={m: p[m][mask] for m in MODELS},
               t=num(rows, 't_camera'), timing={k: num(rows, c) for k, c in TIME.items()}, mask=mask)
    return rec


def scores(y, p):
    e = p - y
    den = float(np.sum((y - y.mean()) ** 2))
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                r2=float(1 - np.sum(e ** 2) / den) if den > 1e-12 else float('nan'))


def pred_signature(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update('|'.join(r.get(k, '') for k in ('t_camera', *PRED.values())).encode())
    return h.hexdigest()


def has_replay(rows):
    return bool(rows) and any(k.startswith('replay_') for k in rows[0])


def _close(a, b, tol=1e-6):
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if np.isnan(x) and np.isnan(y):
        return True
    return abs(x - y) <= tol * max(1., abs(x))


def rows_subset_of_raw(rows, raw_rows):
    """Each cropped row must equal the raw row with the same 'frame' index
    (numerically, CSV float formatting may differ in the last digit)."""
    for x in rows:
        try:
            i = int(float(x['frame']))
        except (KeyError, ValueError):
            return False
        if not 0 <= i < len(raw_rows):
            return False
        y = raw_rows[i]
        for c in ('t_camera', 'finger_width_mm', *PRED.values()):
            if not _close(x.get(c), y.get(c)):
                return False
    return True


# ---------------------------------------------------------------- P1 sources
def p1_raw_index():
    """trial name -> (raw predictions path, version label, model path, mlp_samples)."""
    idx = {}
    for root in sorted((ROOT / 'New/Result').glob('RealTime_Joint_Three_Models_*')):
        for sess in sorted(root.glob('three_model_live_*')):
            ms = sess / 'model_sources.json'
            src = json.loads(ms.read_text(encoding='utf-8-sig')) if ms.exists() else {}
            model = str(src.get('models', ''))
            if 'Mean4' in model:
                version = 'Mean4'
            elif 'LinearFit7' in model or model.endswith('Realtime_Models'):
                version = 'LinearFit7'
            else:
                version = 'unknown:' + Path(model).name
            for p in sess.glob('trial_*/predictions.csv'):
                idx.setdefault(p.parent.name, (p, version, model, src.get('mlp_samples')))
    return idx


def size_from(path, rows, settings):
    s = settings.get('size_cm') if settings else None
    if s is not None:
        return int(s) * 10
    for part in reversed(path.parts):
        if part in ('2', '3', '4'):
            return int(part) * 10
    return None


def load_settings(trial_dir):
    for cand in (trial_dir / 'settings.json', trial_dir.parent / 'settings.json'):
        if cand.exists():
            return json.loads(cand.read_text(encoding='utf-8-sig'))
    return {}


def collect_p1(log):
    raw = p1_raw_index()
    copies = defaultdict(list)
    for base in (DATA / '1101_D/Realtime', DATA / '1101_D/Realtime_New'):
        for p in sorted(base.rglob('trial_*/predictions.csv')):
            copies[p.parent.name].append(p)
    trials = []
    for name, paths in sorted(copies.items()):
        # prefer a copy outside backup folders
        paths.sort(key=lambda q: ('backup' in q.parts, len(q.parts)))
        p = paths[0]
        rows = read_rows(p)
        sigs = {pred_signature(read_rows(q)) for q in paths}
        new_session = 'Realtime_New' in p.parts
        settings = load_settings(p.parent)
        entry = dict(participant='P1', trial=name, source=str(p.relative_to(ROOT)), n_copies=len(paths),
                     copies_identical=len(sigs) == 1, size_mm=size_from(p, rows, settings))
        if new_session:
            ms = json.loads((p.parent.parent / 'model_sources.json').read_text(encoding='utf-8-sig'))
            entry.update(version='LinearFit7_1207', model=ms.get('models'), mlp_samples=ms.get('mlp_samples'),
                         cropped=False, subset_of_raw='n/a (raw session itself)')
        else:
            r = raw.get(name)
            if r is None:
                entry.update(version='unknown', model=None, mlp_samples=settings.get('mlp_samples'),
                             cropped=True, subset_of_raw='raw not found')
            else:
                raw_rows = read_rows(r[0])
                ok = rows_subset_of_raw(rows, raw_rows)
                entry.update(version=r[1], model=r[2], mlp_samples=r[3], cropped=len(rows) < len(raw_rows),
                             subset_of_raw=bool(ok), raw_source=str(r[0].relative_to(ROOT)))
                if entry['size_mm'] is None:
                    entry['size_mm'] = size_from(r[0], raw_rows, load_settings(r[0].parent))
        entry['has_replay_columns'] = has_replay(rows)
        trials.append((entry, rows))
    return trials


def collect_p2(log):
    base = DATA / '1115_Song/Realtime'
    copies = defaultdict(list)
    for p in sorted(base.rglob('trial_*/predictions.csv')):
        if 'crop_history' in p.parts or 'Combined_81' in p.parts:
            continue
        copies[p.parent.name].append(p)
    trials = []
    for name, paths in sorted(copies.items()):
        paths.sort(key=lambda q: ('backup' in q.parts, len(q.parts)))
        p = paths[0]
        rows = read_rows(p)
        settings = load_settings(p.parent)
        sigs = {pred_signature(read_rows(q)) for q in paths}
        entry = dict(participant='P2', trial=name, source=str(p.relative_to(ROOT)), n_copies=len(paths),
                     copies_identical=len(sigs) == 1, size_mm=size_from(p, rows, settings),
                     version='LinearFit7_SongR2', model=settings.get('models') or settings.get('model_dir'),
                     mlp_samples=settings.get('mlp_samples'), cropped=True, subset_of_raw='raw not available',
                     has_replay_columns=has_replay(rows))
        trials.append((entry, rows))
    return trials


def collect_p3(log):
    session = DATA / 'Ferina_Realtime/three_model_live_20261203_143434_370846'
    manifest = json.loads((DATA / '1118_ferina/RealTime/three_model_live_20261203_143434_370846_cropped183/crop_manifest.json')
                          .read_text(encoding='utf-8'))
    trials = []
    for item in manifest['results']:
        p = session / item['trial'] / 'predictions.csv'
        rows = read_rows(p)
        settings = load_settings(p.parent)
        entry = dict(participant='P3', trial=item['trial'], source=str(p.relative_to(ROOT)), n_copies=1,
                     copies_identical=True, size_mm=size_from(p, rows, settings), version='LinearFit5_final_all600',
                     model=settings.get('models') or settings.get('model_dir'), mlp_samples=settings.get('mlp_samples'),
                     crop_status=item['status'], has_replay_columns=has_replay(rows))
        if item['status'] == 'cropped':
            el = num(rows, 'elapsed_s')
            keep = (el >= item['start_original_s'] - 1e-9) & (el <= item['end_original_s'] + 1e-9)
            rows = [r for r, k in zip(rows, keep) if k]
            entry.update(cropped=True, crop_frames_match=len(rows) == item['frames'], subset_of_raw=True)
        else:
            entry.update(cropped=False, subset_of_raw=True)
        trials.append((entry, rows))
    return trials


# ---------------------------------------------------------------- evaluation
def evaluate(trials):
    out = []
    for entry, rows in trials:
        rec = trial_record(rows)
        reason = ''
        if entry.get('crop_status') == 'review_required':
            reason = 'crop boundary not determined (review_required in crop_manifest)'
        elif entry.get('subset_of_raw') is False:
            reason = 'cropped copy does not match raw recording'
        elif rec['common'] < MIN_FRAMES:
            reason = f'fewer than {MIN_FRAMES} common valid frames ({rec["common"]})'
        entry = dict(entry, frames=rec['frames'], common_frames=rec['common'], excluded_reason=reason,
                     aperture_min_mm=float(rec['y'].min()) if rec['common'] else float('nan'),
                     aperture_max_mm=float(rec['y'].max()) if rec['common'] else float('nan'))
        entry['aperture_range_mm'] = entry['aperture_max_mm'] - entry['aperture_min_mm']
        if not reason:
            for m in MODELS:
                s = scores(rec['y'], rec['pred'][m])
                if not np.isfinite(s['r2']):
                    entry['excluded_reason'] = 'zero variance in measured aperture'
                    break
                entry.update({f'{m}_rmse': s['rmse'], f'{m}_mae': s['mae'], f'{m}_r2': s['r2']})
        out.append((entry, rec))
    return out


def summarize(evaluated, label):
    inc = [(e, r) for e, r in evaluated if not e['excluded_reason']]
    if not inc:
        return None
    ally = np.concatenate([r['y'] for _, r in inc])
    rng = float(ally.max() - ally.min())
    for e, _ in inc:
        for m in MODELS:
            e[f'{m}_nrmse'] = 100 * e[f'{m}_rmse'] / rng

    def block(sel):
        res = dict(n_trials=len(sel))
        for m in MODELS:
            for k in ('rmse', 'nrmse', 'r2', 'mae'):
                v = np.array([e[f'{m}_{k}'] for e, _ in sel])
                res[f'{m}_{k}_mean'] = float(v.mean())
                res[f'{m}_{k}_sd'] = float(v.std(ddof=1)) if len(v) > 1 else float('nan')
                res[f'{m}_{k}_median'] = float(np.median(v))
                res[f'{m}_{k}_iqr'] = [float(np.percentile(v, 25)), float(np.percentile(v, 75))]
        res['n_aperture_range_below_15mm'] = int(sum(e['aperture_range_mm'] < 15 for e, _ in sel))
        return res

    summary = dict(group=label, range_mm=rng, d_min_mm=float(ally.min()), d_max_mm=float(ally.max()),
                   all=block(inc), by_size={})
    for size in sorted({e['size_mm'] for e, _ in inc}):
        summary['by_size'][str(size)] = block([(e, r) for e, r in inc if e['size_mm'] == size])
    # timing over included trials, frames with finite values
    timing = {}
    for k in TIME:
        v = np.concatenate([r['timing'][k] for _, r in inc])
        v = v[np.isfinite(v)]
        if len(v):
            timing[k] = dict(mean_ms=float(v.mean()), sd_ms=float(v.std(ddof=1)), max_ms=float(v.max()), n=int(len(v)))
    dt = np.concatenate([np.diff(r['t']) for _, r in inc])
    dt = dt[np.isfinite(dt) & (dt > 0)]
    timing['fps_from_median_dt'] = float(1 / np.median(dt))
    timing['fps_from_mean_dt'] = float(1 / np.mean(dt))
    summary['timing'] = timing
    summary['excluded'] = defaultdict(int)
    for e, _ in evaluated:
        if e['excluded_reason']:
            summary['excluded'][e['excluded_reason'].split(' (')[0]] += 1
    summary['excluded'] = dict(summary['excluded'])
    summary['n_candidates'] = len(evaluated)
    return summary


def main():
    out = ROOT / 'Report' / f'Realtime_AllValid_{datetime.now():%Y%m%d_%H%M%S}'
    out.mkdir(parents=True, exist_ok=False)
    log = []
    groups = {}
    p1 = evaluate(collect_p1(log))
    for version in sorted({e['version'] for e, _ in p1}):
        groups[f'P1_{version}'] = [(e, r) for e, r in p1 if e['version'] == version]
    groups['P1_cropped_live_all_versions'] = [(e, r) for e, r in p1 if e['version'] != 'LinearFit7_1207']
    groups['P2'] = evaluate(collect_p2(log))
    groups['P3'] = evaluate(collect_p3(log))

    summaries = {}
    for label, ev in groups.items():
        # copy entries so NRMSE of one grouping does not overwrite another
        ev = [(dict(e), r) for e, r in ev]
        s = summarize(ev, label)
        if s:
            summaries[label] = s
        groups[label] = ev

    def three(p1_label):
        res = {}
        parts = [summaries[k]['all'] for k in (p1_label, 'P2', 'P3') if k in summaries]
        for m in MODELS:
            for k in ('rmse', 'nrmse', 'r2'):
                v = np.array([p[f'{m}_{k}_mean'] for p in parts])
                res[f'{m}_{k}'] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), participant_values=v.tolist())
        return res

    summaries['three_participants'] = {
        'P1_as_cropped_live_all_versions': three('P1_cropped_live_all_versions'),
        'P1_as_LinearFit7_only': three('P1_LinearFit7'),
    }

    rows = []
    for label, ev in groups.items():
        for e, _ in ev:
            rows.append(dict(group=label, **{k: v for k, v in e.items()}))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('group', 'participant', 'trial'), k))
    with (out / 'per_trial_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / 'summary.json').write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'README.txt').write_text(__doc__, encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
