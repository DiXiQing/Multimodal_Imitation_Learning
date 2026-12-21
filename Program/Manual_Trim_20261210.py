"""Manual trim (user request 2026-12-10), original folder copied first.
Usage: NAME CUT [SIZE_DIR=2] [MODE=end|start]
  end:   keep rows with frame <= CUT
  start: keep rows with frame >= CUT
Kept rows are copied byte-for-byte (segment_frame/segment_elapsed_s keep their original values)."""
import json, shutil, csv, sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]
NAME, CUT = sys.argv[1], int(sys.argv[2])
SD = sys.argv[3] if len(sys.argv) > 3 else '2'
MODE = sys.argv[4] if len(sys.argv) > 4 else 'end'
assert MODE in ('end', 'start')
keep_f = (lambda f: f <= CUT) if MODE == 'end' else (lambda f: f >= CUT)
T = ROOT/'Data'/'1206Yang'/SD/NAME
O = ROOT/'Report'/'Manual_Trim_20261210'/'originals'/NAME
assert not O.exists(); shutil.copytree(T, O)
raw = (T/'camera.csv').read_bytes().splitlines(keepends=True)
hdr = raw[0].decode('utf-8-sig').strip().split(','); fi = hdr.index('frame'); ti = hdr.index('t_camera')
keep = [raw[0]]; n0 = len(raw)-1; kept = []
for line in raw[1:]:
    v = line.decode().split(',')
    if keep_f(int(v[fi])): keep.append(line); kept.append(v)
first, last = kept[0], kept[-1]
(T/'camera.csv').write_bytes(b''.join(keep))
dropped = [p for p in (T/'frames').glob('frame_*.jpg') if not keep_f(int(p.stem.split('_')[1]))]
for p in dropped: p.unlink()
imgs = sorted((T/'frames').glob('frame_*.jpg'))
cap = cv2.VideoCapture(str(O/'grasp_video.mp4')); fps = cap.get(5); w, h = int(cap.get(3)), int(cap.get(4)); cap.release()
vw = cv2.VideoWriter(str(T/'grasp_video.mp4'), cv2.VideoWriter_fourcc(*'FMP4'), fps, (w, h))
for p in imgs:
    im = cv2.imread(str(p)); vw.write(im if im.shape[1::-1] == (w, h) else cv2.resize(im, (w, h)))
vw.release()
s = json.loads((T/'segment.json').read_text(encoding='utf-8'))
src = s['source']; t_end = float(last[ti]); t_st = float(first[ti])
old_start = src['start_frame']
if MODE == 'end':
    src.update(end_row=int(last[fi]), end_frame=int(last[fi]), end_t_camera=t_end)
else:
    from datetime import datetime, timezone, timedelta
    src.update(start_row=int(first[fi]), start_frame=int(first[fi]), start_t_camera=t_st,
               start_time_jst=datetime.fromtimestamp(t_st, timezone(timedelta(hours=9))).isoformat(timespec='milliseconds'))
    if 'pre_action_frames' in s:
        s['pre_action_frames_before_trim'] = s['pre_action_frames']
        s['pre_action_frames'] = max(0, s['pre_action_frames'] - (int(first[fi]) - old_start))
s['frames'] = len(keep)-1; s['duration_s'] = t_end - src['start_t_camera']
s['manual_trim'] = dict(date='2026-12-10', by='user request', mode=MODE, cut_after_frame=CUT if MODE == 'end' else None, keep_from_frame=CUT if MODE == 'start' else None,
    reason='re-opening after closure removed' if MODE == 'end' else 'over-long pre-motion segment removed',
    note='segment_frame/segment_elapsed_s columns keep original values (rows copied verbatim)', rows_before=n0, rows_after=len(keep)-1,
    original_copy=str(O.relative_to(ROOT)), video=f'regenerated from kept frames, FMP4 {fps} fps {w}x{h}')
(T/'segment.json').write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
log = ROOT/'Report'/'Manual_Trim_20261210'/'trim_log.csv'; new = not log.exists()
with open(log, 'a', newline='', encoding='utf-8-sig') as f:
    wr = csv.writer(f)
    if new: wr.writerow(['trial', 'cut_frame', 't_rel_s', 'rows_before', 'rows_after', 'frames_removed', 'original_copy'])
    wr.writerow([f'{SD}/{NAME} ({MODE})', CUT, round((t_end if MODE == 'end' else t_st)-float(raw[1].decode().split(',')[ti]), 3), n0, len(keep)-1, len(dropped), O])
print(NAME, 'rows', n0, '->', len(keep)-1, 'imgs', len(imgs), 'removed', len(dropped), 'video fps', fps)
