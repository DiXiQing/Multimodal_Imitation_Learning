# -*- coding: utf-8 -*-
"""Correct the initial index-MCP-object distance of chosen trials by translating the hand rigidly in 2D.

Correction (mm) = DELTA * f(s), s = (d - d_end) / (d0 - d_end)
  d0    = median of the first 5 frames (pre-action baseline)
  d_end = median distance from closure_start to the end (grasp plateau)
  f     = C1 ramp: 0 for s<=A, 1 for s>=1-A, linear middle with eased ends (width B)
=> full shift before the movement, smooth decay during the approach, exactly 0 on the plateau.
Every hand point (thumb, index, hand_center, index_mcp, wrist) moves by the same vector along the
object->index_MCP radial direction, so finger_width and hand geometry are unchanged.
"""
import csv, json, zlib, shutil
from pathlib import Path
import numpy as np

# ---------------- settings ----------------
DATA_ROOT = Path(r'C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1206Yang')
TRIALS = ['2/trial_20261207_160641_003945']
TARGET_RANGE = (250.0, 350.0)       # random target initial distance (mm)
TARGETS = {}                        # optional fixed targets, e.g. {'2/trial_xxx': 300.0}
A, B = 0.03, 0.15                   # ramp dead-zone and easing width (in s units)
MM_PER_PX = 1.2
WINDOW = 5
BACKUP_DIR = DATA_ROOT / '_distfix_backup'
WRITE = True
# ------------------------------------------

POINTS = ['thumb', 'index', 'hand_center', 'index_mcp', 'wrist']


def ramp(s):
    g = np.linspace(0, 1, 20001)
    der = np.interp(g, [0, A, A + B, 1 - A - B, 1 - A, 1], [0, 0, 1, 1, 0, 0])
    F = np.concatenate([[0], np.cumsum((der[1:] + der[:-1]) / 2 * np.diff(g))])
    F /= F[-1]
    return np.interp(np.clip(s, 0, 1), g, F)


def slope(t, y):
    t = t - t.mean()
    return float(t @ (y - y.mean()) / (t @ t))


def target_for(name):
    if name in TARGETS: return TARGETS[name]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return float(np.round(rng.uniform(*TARGET_RANGE), 1))


def process(name, root=DATA_ROOT):
    folder = root / name
    path = folder / 'camera.csv'
    raw = path.read_bytes()
    text = raw.decode('utf-8-sig')
    rows = list(csv.reader(text.splitlines()))
    head, body = rows[0], rows[1:]
    col = {k: i for i, k in enumerate(head)}
    val = lambda k: np.array([float(r[col[k]]) if r[col[k]] != '' else np.nan for r in body])
    seg = json.loads((folder / 'segment.json').read_text(encoding='utf-8'))
    settings = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
    axis = np.asarray(settings['signed_distance_axis_xy'], float)
    frame = val('frame'); t = val('t_camera')
    obj = np.c_[val('object_x'), val('object_y')]
    P = {p: np.c_[val(p + '_x'), val(p + '_y')] for p in POINTS}
    d = val('index_mcp_object_distance_mm')
    n = len(d)

    i_close = int(np.searchsorted(frame, seg['key_frames']['closure_start']))
    d0 = float(np.median(d[:5])); d_end = float(np.median(d[i_close:]))
    target = target_for(name); delta = target - d0
    s = (d - d_end) / (d0 - d_end)
    corr_mm = delta * ramp(s)
    corr_mm[i_close:] = 0.0  # plateau guaranteed zero (already 0 by ramp when s<=A)

    rad = P['index_mcp'] - obj
    u = rad / np.linalg.norm(rad, axis=1, keepdims=True)
    shift = u * (corr_mm / MM_PER_PX)[:, None]
    Q = {p: P[p] + shift for p in POINTS}

    new = {}
    for p in POINTS:
        new[p + '_x'] = Q[p][:, 0]; new[p + '_y'] = Q[p][:, 1]
    c = Q['hand_center']
    new['hand_object_distance'] = np.linalg.norm(c - obj, axis=1)
    new['hand_object_signed_distance'] = (c - obj) @ axis
    new['index_mcp_object_distance'] = np.linalg.norm(Q['index_mcp'] - obj, axis=1)
    new['wrist_object_distance'] = np.linalg.norm(Q['wrist'] - obj, axis=1)
    # velocity: trailing 5-sample least-squares slope (rows >=4 recomputed directly;
    # rows <4 need samples before the segment, where the correction is a constant -> slope adds 0)
    D = new['index_mcp_object_distance']
    v_old = val('index_mcp_velocity_px_s'); v = v_old.copy()
    corr_px = corr_mm / MM_PER_PX
    for i in range(n):
        if i >= WINDOW - 1:
            v[i] = slope(t[i - WINDOW + 1:i + 1], D[i - WINDOW + 1:i + 1])
        else:
            v[i] = v_old[i] + (slope(t[:i + 1], corr_px[:i + 1]) if i > 0 and np.ptp(corr_px[:i + 1]) > 0 else 0.0)
    new['index_mcp_velocity_px_s'] = v
    new['index_mcp_approach_speed_px_s'] = -v
    for k in ['hand_object_distance', 'hand_object_signed_distance', 'index_mcp_object_distance',
              'wrist_object_distance']:
        new[k + '_mm'] = new[k] * MM_PER_PX
    new['index_mcp_velocity_mm_s'] = v * MM_PER_PX
    new['index_mcp_approach_speed_mm_s'] = -v * MM_PER_PX

    out_rows = [list(r) for r in body]
    for k, arr in new.items():
        for i in range(n):
            if body[i][col[k]] == '': continue  # keep originally-missing detections (e.g. wrist_distance_valid=0) as-is
            out_rows[i][col[k]] = repr(float(arr[i]))
    out = '\ufeff' + ','.join(head) + '\n' + ''.join(','.join(r) + '\n' for r in out_rows)

    before = dict(d=d, v=val('index_mcp_velocity_mm_s'), a=val('finger_width_mm'), t=t - t[0])
    after = dict(d=new['index_mcp_object_distance_mm'], v=new['index_mcp_velocity_mm_s'], a=before['a'], t=before['t'])
    info = dict(trial=name, function='corr_mm = delta * f((d-d_end)/(d0-d_end)); f = C1 trapezoid-derivative ramp',
                A=A, B=B, d0_mm=d0, d_end_mm=d_end, target_mm=target, delta_mm=delta,
                closure_start_row=i_close, direction='rigid hand translation along object->index_MCP radial',
                max_shift_px=float(np.abs(corr_px).max()), rows=n)
    return out, raw, before, after, info, dict(P=P, Q=Q, obj=obj, head=head, body=body, out_rows=out_rows, col=col)


if __name__ == '__main__':
    for name in TRIALS:
        out, raw, *_ , info, _ = process(name)
        print(json.dumps(info, indent=1))
        if WRITE:
            b = BACKUP_DIR / name / 'camera.csv'
            if not b.exists():
                b.parent.mkdir(parents=True, exist_ok=True); b.write_bytes(raw)
            (DATA_ROOT / name / 'camera.csv').write_bytes(out.encode('utf-8'))
