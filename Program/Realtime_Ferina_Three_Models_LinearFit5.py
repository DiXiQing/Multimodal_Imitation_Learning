"""Live comparison of the three joint models with the causal five-frame linear-fit velocity."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from concurrent.futures import ThreadPoolExecutor
import sys
if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(errors="backslashreplace")
import argparse

import csv
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from scipy.interpolate import BSpline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'Data/Ferina_Realtime'
DEFAULT_MODELS = ROOT / 'Data/1118_ferina/Result/Ferina_Three_Models_LinearFit5_CurrentV_CV5_20261202_195842_233260/final_all600'
KEYS = ['predicted_function_mm', 'predicted_mlp_mm', 'predicted_lstm_mm']
LABELS = ['Function', 'MLP 5f (MC median)', 'LSTM Full']
COLORS = ['#3485b8', '#e59a32', '#519e58']


def crop_camera_frame(frame, margins):
    """Crop without rescaling; all following coordinates use this cropped origin."""
    left, top, right, bottom = margins
    h, w = frame.shape[:2]
    if any(not isinstance(v, int) or v < 0 for v in margins):
        raise ValueError('裁剪值必须为非负整数')
    cw, ch = w-left-right, h-top-bottom
    if cw < 64 or ch < 64:
        raise ValueError('裁剪后宽、高均需至少 64 px')
    if cw % 2 or ch % 2:
        raise ValueError('为保证视频尺寸一致，裁剪后宽、高需为偶数；请将对应裁剪值调整 1 px')
    return frame[top:h-bottom, left:w-right].copy()

def color_ranges(color, black_max=60, saturation_max=120, color_s_min=140, color_v_min=50):
    if color == 'black':
        return [((0, 0, 0), (179, saturation_max, black_max))]
    if color == 'blue':
        return [((90, color_s_min, color_v_min), (135, 255, 255))]
    if color == 'red':
        return [((0, color_s_min, color_v_min), (8, 255, 255)),
                ((172, color_s_min, color_v_min), (179, 255, 255))]
    raise ValueError(f'Unsupported object color: {color}')

def detect_cube(frame, black_max=60, saturation_max=120, min_area=500,
                color='black', color_s_min=140, color_v_min=50, max_area=None):
    # Same black HSV range, 5x5 opening/closing, fill filter and largest-box
    # selection as the config.detect_cube used by Record_mediapipe_continuous.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2],np.uint8)
    for lower,upper in color_ranges(color,black_max,saturation_max,color_s_min,color_v_min):
        mask = cv2.bitwise_or(mask,cv2.inRange(hsv,lower,upper))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        # Match the displayed/saved object_area (bounding-box pixels), not contour area.
        if max_area is not None and w*h > max_area:
            continue
        if cv2.contourArea(contour) / max(w*h, 1) < .30:
            continue
        candidates.append((float(w*h), (x, y, w, h)))
    return (max(candidates, key=lambda item: item[0]) if candidates else (0., None)), mask

def detect_fingers(frame, hands):
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not result.multi_hand_landmarks:
        return None, None, None
    landmarks = result.multi_hand_landmarks[0]
    h, w = frame.shape[:2]
    points = [np.array([landmarks.landmark[i].x*w, landmarks.landmark[i].y*h]) for i in (4, 8)]
    if any(not (0 <= p[0] < w and 0 <= p[1] < h) for p in points):
        return None, None, landmarks
    return *points, landmarks

class JointMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7,32),nn.ReLU(),nn.Dropout(.1),
                                 nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self, x):
        return self.net(x).reshape(-1)

class JointLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(32, 1))

    def forward(self, features):
        hidden, _ = self.lstm(features)
        return self.head(hidden).squeeze(-1)


class ComparisonEngine:
    gap = .10

    def __init__(self, args):
        self.size = args.size_cm
        self.mlp_samples = args.mlp_samples
        self.lstm_samples = args.lstm_samples
        fn = json.loads((args.models/'function.json').read_text(encoding='utf-8-sig'))
        self.function_spec = fn
        if fn['velocity_method'] != 'LinearFit5':
            raise ValueError('Expected the LinearFit5 model bundle.')
        self.velocity_scaling = fn['velocity_scaling']
        self.set_size(args.size_cm)
        self.low, self.span = fn['train_x_min'], fn['train_x_range']
        self.mlp, self.lstm = JointMLP(), JointLSTM()
        self.scales = []
        for model, name in [(self.mlp,'mlp5.pth'),(self.lstm,'lstm_full.pth')]:
            path = args.lstm_checkpoint if model is self.lstm and args.lstm_checkpoint else args.models/name
            ck = torch.load(path,map_location='cpu',weights_only=True)
            if (ck['velocity_method'] != fn['velocity_method']
                    or (path == args.models/name and ck['velocity_scaling'] != self.velocity_scaling)):
                raise ValueError(f'Velocity settings differ in {name}')
            if model is self.lstm:
                self.lstm_velocity_scaling = ck['velocity_scaling']
            model.load_state_dict(ck['state_dict'])
            model.eval()
            self.scales.append((float(ck['mean_mm']),float(ck['std_mm'])))
        if self.mlp_samples > 1:
            self.mlp.net[2].train()
        if self.lstm_samples > 1:
            self.lstm.head[0].train()
        self.reset()

    def set_size(self, size):
        if size not in (2, 3, 4):
            raise ValueError('Expected cube size 2, 3 or 4 cm')
        self.size = size
        spec = self.function_spec
        base, slope, velocity = np.asarray(spec['coefficients']).reshape(3, -1)
        self.function = BSpline(spec['knots'], base + (size - 3) * slope, spec['degree'])
        self.velocity_function = BSpline(spec['knots'], velocity, spec['degree'])
        self.reset()

    def reset(self,clear_initial=True):
        self.history = deque(maxlen=5)
        self.velocity_mm_s = np.nan
        self.state = self.previous = None
        if clear_initial:
            self.initial_distance = None
        self.normalized_distance = np.nan
        self.last_timing = dict.fromkeys(('function_ms','mlp_5f_ms','lstm_full_ms'), np.nan)

    @torch.inference_mode()
    def step(self,distance,timestamp,frame):
        if distance is None or not np.isfinite(distance) or distance <= 0 or not np.isfinite(timestamp):
            self.reset(False)
            return dict.fromkeys(KEYS,np.nan),False,True
        gap = self.previous is not None and (frame-self.previous[1]!=1 or
                                             not 0 < timestamp-self.previous[0] <= self.gap)
        if gap:
            self.reset(False)
        if self.initial_distance is None:
            self.initial_distance = distance
        self.previous = timestamp,frame
        self.history.append((distance,timestamp))
        self.velocity_mm_s = np.nan
        if len(self.history) < 5:
            return dict.fromkeys(KEYS, np.nan), False, gap

        distances, times = np.asarray(self.history).T
        centered_t = times - times.mean()
        self.velocity_mm_s = float(centered_t @ (distances-distances.mean()) / (centered_t @ centered_t))
        scale = self.velocity_scaling
        velocity = (self.velocity_mm_s-scale['mean_mm_s'])/scale['std_mm_s']
        history = distances[-5:]/self.initial_distance
        x = self.normalized_distance = history[-1]

        start = time.perf_counter()
        spline_x = (x-self.low)/self.span
        function = float(self.function(spline_x) + velocity*self.velocity_function(spline_x))
        self.last_timing['function_ms'] = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        features = torch.tensor([*history,self.size,velocity],dtype=torch.float32)
        result = self.mlp(features.expand(self.mlp_samples,-1))
        mean,std = self.scales[0]
        mlp = torch.quantile(result,.5).item()*std+mean
        self.last_timing['mlp_5f_ms'] = (time.perf_counter()-start)*1000

        start = time.perf_counter()
        scale = self.lstm_velocity_scaling
        lstm_velocity = (self.velocity_mm_s-scale['mean_mm_s'])/scale['std_mm_s']
        features = torch.tensor([[[x,self.size,lstm_velocity]]],dtype=torch.float32)
        hidden,self.state = self.lstm.lstm(features,self.state)
        result = self.lstm.head(hidden[0].expand(self.lstm_samples,-1)).flatten()
        mean,std = self.scales[1]
        lstm = torch.quantile(result,.5).item()*std+mean
        self.last_timing['lstm_full_ms'] = (time.perf_counter()-start)*1000
        return dict(zip(KEYS,(function,mlp,lstm))),True,gap


def check_models(engine):
    distances = np.linspace(325, 42, 40) + np.sin(np.arange(40)/2)
    stamps = 100 + np.cumsum(.032 + .002*np.cos(np.arange(40)))
    for size in (2, 3, 4):
        engine.set_size(size)
        expected_features = []
        observed_lstm = []
        for i, (distance, stamp) in enumerate(zip(distances, stamps)):
            values, common, _ = engine.step(distance, stamp, i)
            assert common == (i >= 4)
            if not common:
                continue
            k = i
            velocity = np.polyfit(stamps[k-4:k+1] - stamps[k], distances[k-4:k+1], 1)[0]
            np.testing.assert_allclose(engine.velocity_mm_s, velocity)
            assert all(np.isfinite(list(values.values())))
            scale = engine.lstm_velocity_scaling
            expected_features.append([distances[k]/distances[0], size,
                                      (velocity-scale['mean_mm_s'])/scale['std_mm_s']])
            observed_lstm.append(values[KEYS[2]])
        if engine.lstm_samples == 1:
            with torch.inference_mode():
                prediction = engine.lstm(torch.tensor([expected_features], dtype=torch.float32))
            mean, std = engine.scales[1]
            np.testing.assert_allclose(observed_lstm, prediction.numpy().ravel()*std+mean, atol=1e-4)
        _, common, gap = engine.step(42, 103, 40)
        assert gap and not common and engine.state is None
    print('PASS: three sizes, causal velocity parity, LSTM state parity, and gap reset.')



def write_csv(path, rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def score_rows(rows):
    common=[r for r in rows if r['common_valid'] and all(np.isfinite(r[k]) for k in ['finger_width_mm',*KEYS])]
    result=[]
    for key,label in zip(KEYS,LABELS):
        if not common:continue
        y=np.array([r['finger_width_mm'] for r in common]);p=np.array([r[key] for r in common]);e=p-y
        denominator=np.sum((y-y.mean())**2)
        result.append(dict(model=label,frames=len(y),mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),
                           r2=float(1-(e*e).sum()/denominator) if denominator>1e-12 else None))
    return result

def plot_scores(path,scores):
    if not scores:return
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,key,title in zip(axes,['mae','rmse','r2'],['MAE (mm)','RMSE (mm)','R²']):
        bars=ax.bar(LABELS,[r[key] if r[key] is not None else np.nan for r in scores],color=COLORS)
        ax.bar_label(bars,fmt='%.3f' if key=='r2' else '%.2f',padding=3)
        ax.tick_params(axis='x',labelsize=7);ax.set_title(title);ax.margins(y=.25);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(Path(path).with_suffix('.'+ext),dpi=180)
    plt.close(fig)

def export_synchronized_video(path, rows):
    """Combine the recorded camera frames with the predictions available at each frame."""
    source = path / 'annotated_video.mp4'
    output = path / 'synchronized_demo.mp4'
    temporary = path / 'synchronized_demo.partial.mp4'
    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open {source.name}')
        camera_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        camera_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        elapsed = rows[-1]['elapsed_s']
        fps = (len(rows) - 1) / elapsed if elapsed > 0 else cap.get(cv2.CAP_PROP_FPS)
        # Keep both panels at their original aspect ratio.
        plot_height = camera_height + camera_height % 2
        plot_width = round(plot_height * 720 / 300 / 2) * 2
        width = camera_width + plot_width
        width += width % 2
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps, (width, plot_height))
        if not writer.isOpened():
            raise RuntimeError('Cannot create synchronized demo video')
        for index in range(len(rows)):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Camera video ended before CSV row {index + 1}')
            graph = cv2.resize(chart(rows[:index + 1]), (plot_width, plot_height))
            panel = np.full((plot_height, width, 3), 255, dtype=np.uint8)
            panel[:camera_height, :camera_width] = frame
            panel[:, camera_width:camera_width + plot_width] = graph
            writer.write(panel)
        if cap.read()[0]:
            raise RuntimeError('Camera video contains more frames than the prediction CSV')
        writer.release()
        check = cv2.VideoCapture(str(temporary))
        try:
            if not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != len(rows):
                raise RuntimeError('Synchronized demo frame count mismatch')
        finally:
            check.release()
        temporary.replace(output)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)


class LiveTrial:
    def __init__(self,session,frame_shape,fps,metadata):
        self.path=session/f'trial_{datetime.now():%Y%m%d_%H%M%S_%f}';self.path.mkdir()
        self.rows=[];self.start_time=None;self.closed=False
        self.metadata=metadata
        self.file=(self.path/'predictions.csv').open('w',newline='',encoding='utf-8-sig');self.writer=None
        h,w=frame_shape[:2]
        self.raw_video=cv2.VideoWriter(str(self.path/'raw_video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        self.video=cv2.VideoWriter(str(self.path/'annotated_video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not self.video.isOpened() or not self.raw_video.isOpened():
            self.video.release();self.raw_video.release();self.file.close();raise RuntimeError('Cannot create trial videos.')
        (self.path/'settings.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')

    def write_frame(self,row,raw,display):
        labels = [f"Measured: {row['finger_width_mm']:.1f} mm"]
        for name, key in zip(('Function', 'MLP', 'LSTM'), KEYS):
            value = row[key]
            labels.append(f'{name}: {value:.1f} mm' if np.isfinite(value) else f'{name}: --')
        for j, label in enumerate(labels):
            xy = (10, 25+j*23)
            cv2.putText(display,label,xy,0,.55,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(display,label,xy,0,.55,(255,255,255),1,cv2.LINE_AA)
        if self.start_time is None:self.start_time=row['t_camera']
        row=dict(frame=len(self.rows),elapsed_s=row['t_camera']-self.start_time,**row)
        if self.writer is None:
            self.writer=csv.DictWriter(self.file,fieldnames=list(row));self.writer.writeheader()
        self.writer.writerow(row);self.file.flush();self.rows.append(row)
        self.raw_video.write(raw);self.video.write(display)

    def close(self):
        if self.closed:return
        self.closed=True;self.file.close();self.raw_video.release();self.video.release()
        self.demo_status = '这次没有录到画面。'
        if self.rows:
            try:
                export_synchronized_video(self.path, self.rows)
            except (RuntimeError, OSError, cv2.error) as exc:
                self.demo_status = f'录像和预测已保存，同步视频导出失败：{exc}'
            else:
                self.demo_status = f"同步视频已保存：{(self.path / 'synchronized_demo.mp4').resolve()}"
            print(self.demo_status, flush=True)
        scores=score_rows(self.rows);write_csv(self.path/'metrics_common_frames.csv',scores)
        plot_scores(self.path/'metrics_comparison',scores)
        dt=np.diff([r['t_camera'] for r in self.rows])
        diagnostics=dict(saved_frames=len(self.rows),valid_frames=int(sum(bool(r['valid']) for r in self.rows)),
            common_frames=int(sum(bool(r['common_valid']) for r in self.rows)),input_gap_resets=int(sum(bool(r['reset_on_gap']) for r in self.rows)),
            observed_fps=float(1/np.mean(dt)) if len(dt) and np.mean(dt)>0 else None,
            mean_inference_ms=float(np.mean([r['inference_ms'] for r in self.rows if np.isfinite(r['inference_ms'])])) if any(np.isfinite(r['inference_ms']) for r in self.rows) else None,
            p95_inference_ms=float(np.percentile([r['inference_ms'] for r in self.rows if np.isfinite(r['inference_ms'])],95)) if any(np.isfinite(r['inference_ms']) for r in self.rows) else None,
            mean_detection_ms=float(np.mean([r['detection_ms'] for r in self.rows])) if self.rows else None,
            timing_scope='processing_before_save_ms excludes CSV/video writing, chart and display; observed_fps includes frame loop and pacing')
        (self.path/'timing_and_coverage.json').write_text(json.dumps(diagnostics,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
        fig,ax=plt.subplots(figsize=(11,4.5))
        if self.rows:
            t=[r['elapsed_s'] for r in self.rows]
            measured=[r['finger_width_mm'] if r['valid'] else np.nan for r in self.rows]
            ax.plot(t,measured,color='#222222',lw=2,label='Measured')
            for key,label,color in zip(KEYS,LABELS,COLORS):ax.plot(t,[r[key] for r in self.rows],color=color,label=label,lw=1.4)
            ax.legend()
        ax.set(xlabel='Time from trial start (s)',ylabel='Aperture (mm)');ax.grid(alpha=.2);fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(self.path/f'prediction_comparison.{ext}',dpi=180)
        plt.close(fig)
        return scores

def chart(rows):
    image=np.full((300,720,3),255,np.uint8)
    cv2.putText(image,'Measured / Function / MLP / LSTM',(14,22),0,.55,(40,40,40),1,cv2.LINE_AA)
    if len(rows)<2:return image
    times=np.array([r['elapsed_s'] for r in rows]);last=max(float(times[-1]),1.)
    data=[np.array([r['finger_width_mm'] if r['valid'] else np.nan for r in rows])]+[np.array([r[k] for r in rows]) for k in KEYS]
    finite=np.concatenate(data);finite=finite[np.isfinite(finite)]
    upper=max(110.,float(finite.max())+5) if len(finite) else 110.
    lower=min(0.,float(finite.min())-5) if len(finite) else 0.
    for values,color in zip(data,[(30,30,30),(184,133,52),(50,154,229),(88,158,81)]):
        for i in range(1,len(times)):
            if not np.isfinite(values[i-1:i+1]).all():continue
            a=(int(45+times[i-1]/last*650),int(260-(values[i-1]-lower)/(upper-lower)*210))
            b=(int(45+times[i]/last*650),int(260-(values[i]-lower)/(upper-lower)*210))
            cv2.line(image,a,b,color,1,cv2.LINE_AA)
    cv2.line(image,(45,50),(45,260),(120,120,120),1);cv2.line(image,(45,260),(695,260),(120,120,120),1)
    cv2.putText(image,f'0 - {last:.1f} s | Aperture {lower:.0f}..{upper:.0f} mm',(45,286),0,.5,(50,50,50),1)
    return image

def size_settings(size):
    dataset = ROOT / 'Data/1118_ferina' / str(size)
    candidates = sorted(p for p in dataset.glob('2026*/settings.json')
                        if all(k in json.loads(p.read_text(encoding='utf-8-sig')) for k in ('width','height','object_color'))) 
    if not candidates:
        raise ValueError(f'No detection settings for {size*10} mm')
    path = candidates[0]
    return path, json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',type=Path,default=DEFAULT_MODELS)
    parser.add_argument(
        '--lstm-checkpoint', type=Path,
        default=None,
        help='LSTM checkpoint with its own velocity scaling',
    )
    parser.add_argument('--size-cm',type=int,choices=(2,3,4),default=3)
    parser.add_argument('--settings',type=Path)
    parser.add_argument('--mm-per-px',type=float)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--camera',type=int,default=1)
    parser.add_argument('--fps',type=float,default=30.)
    parser.add_argument('--max-object-shift',type=float,default=40.)
    parser.add_argument('--mlp-samples',type=int,default=1)
    parser.add_argument('--lstm-samples',type=int,default=1,help='1 uses normal inference; >1 uses output-layer MC median')
    parser.add_argument('--extra-left-crop',type=int,default=0,help='Optional additional left crop in pixels; no rescaling')
    parser.add_argument('--check-models',action='store_true')
    args=parser.parse_args()
    if args.extra_left_crop < 0: parser.error('extra-left-crop must be nonnegative')
    if min(args.fps,args.max_object_shift,args.mlp_samples,args.lstm_samples)<=0:
        parser.error('FPS, shift limit and sample counts must be positive')
    torch.set_num_threads(1)
    engine=ComparisonEngine(args)
    if args.check_models:
        check_models(engine)
        return
    presets = {size: size_settings(size) for size in (2, 3, 4)}
    engine.settings_file, engine.settings = presets[args.size_cm]
    if args.settings:
        engine.settings_file = args.settings
        engine.settings = json.loads(args.settings.read_text(encoding='utf-8-sig'))
        presets[args.size_cm] = (args.settings, engine.settings)
    calibration=engine.settings.get('pixel_calibration') or {}
    engine.mm_per_px=args.mm_per_px if args.mm_per_px is not None else float(calibration.get('mm_per_px',np.nan))
    if not np.isfinite(engine.mm_per_px) or engine.mm_per_px<=0:
        parser.error('Provide valid mm/px calibration')
    for _, preset in presets.values():
        preset['v'] = 40
    engine.settings['v'] = 40
    engine.settings['pixel_calibration']=dict(calibration,mm_per_px=engine.mm_per_px)
    LABELS[1]='MLP 5f (MC median)' if args.mlp_samples>1 else 'MLP 5f'
    LABELS[2]='LSTM Full (MC median)' if args.lstm_samples>1 else 'LSTM Full'
    import tkinter as tk
    from tkinter import messagebox,ttk
    import mediapipe as mp
    settings=engine.settings
    margins=tuple(int(settings.get('crop_margins_px',{}).get(k,0)) for k in ('left','top','right','bottom'))
    expected=(int(settings['width']),int(settings['height']))
    source_width = int(settings.get('camera_source_width', expected[0]+margins[0]+margins[2]))
    extra_left_crop = args.extra_left_crop
    if expected[0] <= extra_left_crop:
        parser.error('Camera view is too narrow for the extra 100 px left crop.')
    margins = (margins[0]+extra_left_crop, *margins[1:])
    expected = (expected[0]-extra_left_crop, expected[1])
    color=settings.get('object_color','black')
    session=args.output/f'three_model_live_{datetime.now():%Y%m%d_%H%M%S_%f}'
    session.mkdir(parents=True,exist_ok=False)
    (session/'model_sources.json').write_text(json.dumps(dict(models=str(args.models.resolve()),lstm_checkpoint=str((args.lstm_checkpoint or args.models/"lstm_full.pth").resolve()),initial_size_cm=args.size_cm,mlp_samples=args.mlp_samples,lstm_samples=args.lstm_samples,files=['function.json','mlp5.pth','lstm_full.pth'],distance='index_mcp_object_distance_mm / trial initial distance',settings_source=str(engine.settings_file),mm_per_px=engine.mm_per_px,common_frame_rule='Least-squares velocity from the trailing five frames; current-frame output; LSTM starts on first valid velocity target',units='mm',video_timing='Nominal FPS video; use CSV timestamps for actual time'),indent=2),encoding='utf-8')
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
    if not cap.isOpened():raise RuntimeError('Cannot open camera.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,source_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,int(settings.get('camera_source_height',expected[1]+margins[1]+margins[3])))
    cap.set(cv2.CAP_PROP_FPS,args.fps)
    hands=mp.solutions.hands.Hands(max_num_hands=1,min_detection_confidence=.5,min_tracking_confidence=.5)
    ui=tk.Tk();ui.title('Ferina | LinearFit5 三模型实时对比');ui.geometry('480x860')
    panel_canvas=tk.Canvas(ui,highlightthickness=0)
    panel_scroll=tk.Scrollbar(ui,orient='vertical',command=panel_canvas.yview)
    panel_scroll.pack(side='right',fill='y');panel_canvas.pack(side='left',fill='both',expand=True)
    panel_canvas.configure(yscrollcommand=panel_scroll.set)
    body=tk.Frame(panel_canvas);body_window=panel_canvas.create_window((0,0),window=body,anchor='nw')
    body.bind('<Configure>',lambda event:panel_canvas.configure(scrollregion=panel_canvas.bbox('all')))
    panel_canvas.bind('<Configure>',lambda event:panel_canvas.itemconfigure(body_window,width=event.width))
    panel_canvas.bind_all('<MouseWheel>',lambda event:panel_canvas.yview_scroll(-int(event.delta/120),'units'))
    status=tk.StringVar(value='手放回起点，确认物体和手部检测，再按 N 开始。')
    size_label=tk.StringVar(value=f'{engine.size*10} mm | {color}')
    tk.Label(body,textvariable=size_label,font=('',13)).pack(pady=6)
    distance_label = tk.StringVar(value='手–物距离 — mm')
    tk.Label(body, textvariable=distance_label, font=('', 16, 'bold')).pack(pady=(0, 6))
    tk.Label(body,text=f'Calibration: {engine.mm_per_px:.6g} mm/px',wraplength=395).pack()
    tk.Label(body,textvariable=status,wraplength=395,justify='left').pack(fill='x',padx=8)
    controls=[]
    values={key:tk.IntVar(value=int(settings.get(key,default))) for key,default in [('v',60),('s',120),('area',500),('max_area',640000),('color_s_min',140),('color_v_min',50)]}
    for label,key in [('黑色亮度上限','v'),('黑色饱和度上限','s'),('颜色饱和度下限','color_s_min'),('颜色亮度下限','color_v_min'),('最小面积','area')]:
        control=tk.Scale(body,label=label,variable=values[key],from_=0,to=3000 if key=='area' else 255,orient='horizontal',length=350);control.pack();controls.append(control)
    row=tk.Frame(body);row.pack();tk.Label(row,text='最大物体面积 px²').pack(side='left')
    entry=tk.Entry(row,textvariable=values['max_area'],width=12);entry.pack(side='left');controls.append(entry)
    mask_option=tk.BooleanVar(value=False);tk.Checkbutton(body,text='显示检测掩膜',variable=mask_option).pack()
    trial=None;axis=None;origin=None;locked=None;latest=None;closing=False;completed=[];last_plot=np.full((300,720,3),255,np.uint8)
    detection={k:v.get() for k,v in values.items()}

    source_dimensions = None
    crop_box=tk.LabelFrame(body,text='视野裁剪（像素，不拉伸）');crop_box.pack(fill='x',padx=8,pady=6)
    crop_text=[tk.StringVar(value=str(v)) for v in margins]
    crop_inputs=tk.Frame(crop_box);crop_inputs.pack(fill='x',padx=4,pady=3)
    for index,label,row,col in [(0,'裁掉左侧',0,0),(2,'裁掉右侧',0,2),(1,'裁掉顶部',1,0),(3,'裁掉底部',1,2)]:
        tk.Label(crop_inputs,text=label,anchor='w').grid(row=row,column=col,sticky='w',padx=(0,5),pady=2)
        entry=tk.Entry(crop_inputs,textvariable=crop_text[index],width=8)
        entry.grid(row=row,column=col+1,sticky='ew',padx=(0,12),pady=2);controls.append(entry)
    crop_inputs.columnconfigure(1,weight=1);crop_inputs.columnconfigure(3,weight=1)
    crop_info=tk.StringVar(value='输入四边裁剪像素，应用后重新确认手和物体。')
    tk.Label(crop_box,textvariable=crop_info,wraplength=420,justify='left').pack(fill='x')
    def apply_crop(reset=False):
        nonlocal margins,expected,locked,latest,axis,origin,last_plot
        if trial is not None:
            messagebox.showinfo('视野裁剪','请先结束并保存当前试次，再调整裁剪。');return
        try:
            proposed=(0,0,0,0) if reset else tuple(int(v.get().strip()) for v in crop_text)
            if source_dimensions is None:raise ValueError('等待摄像头预览后再应用裁剪')
            w,h=source_dimensions
            cropped=crop_camera_frame(np.empty((h,w,3),dtype=np.uint8),proposed)
        except (ValueError,tk.TclError) as exc:
            messagebox.showerror('裁剪范围',str(exc));return
        margins=proposed;expected=(cropped.shape[1],cropped.shape[0])
        for var,value in zip(crop_text,margins):var.set(str(value))
        locked=latest=axis=origin=None;engine.reset()
        last_plot=np.full((300,720,3),255,np.uint8)
        settings.update(width=expected[0],height=expected[1],camera_source_width=w,camera_source_height=h,
                        crop_margins_px=dict(zip(('left','top','right','bottom'),margins)))
        (session/'current_view_settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
        crop_info.set(f'原画面 {w}×{h} → 裁剪后 {expected[0]}×{expected[1]}；不缩放，mm/px 保持不变。')
        status.set('裁剪已应用，旧中心锁定与输入历史已清除；请重新确认物体和手部。')
    crop_buttons=tk.Frame(crop_box);crop_buttons.pack(fill='x')
    for label,command in [('应用裁剪',apply_crop),('恢复完整视野',lambda:apply_crop(True))]:
        button=tk.Button(crop_buttons,text=label,command=command);button.pack(side='left',expand=True,fill='x');controls.append(button)

    selected_size = tk.IntVar(value=engine.size)

    def switch_size():
        nonlocal color, locked, latest, detection
        if trial is not None:
            selected_size.set(engine.size)
            return
        size = selected_size.get()
        path, preset = presets[size]
        engine.set_size(size)
        color = preset.get('object_color', 'black')
        for key, var in values.items():
            if key in preset:
                var.set(int(preset[key]))
        detection = {key: var.get() for key, var in values.items()}
        locked = latest = None
        size_label.set(f'{size*10} mm | {color}')
        status.set('已切换尺寸。检测到手和方块后，按 N 开始。')

    size_row = tk.Frame(body)
    size_row.pack(after=body.winfo_children()[0], pady=4)
    for size in (2, 3, 4):
        button = tk.Radiobutton(size_row, text=f'{size*10} mm', value=size,
                                variable=selected_size, command=switch_size)
        button.pack(side='left', padx=5)
        controls.append(button)

    save_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='trial-save')
    save_future=None
    def save_finished(finished):
        scores=finished.close()
        for r in scores:
            completed.append(dict(trial=finished.path.name,size_cm=finished.metadata['size_cm'],
                                  target_distance_mm=finished.metadata['target_distance_mm'],
                                  target_s=finished.metadata['target_movement_s'],**r))
        write_csv(session/'trial_metrics.csv',completed)
        summary = []
        for size in ('all', 2, 3, 4):
            for label in LABELS:
                for metric in ('mae', 'rmse', 'r2'):
                    values = [r[metric] for r in completed if r['model']==label
                              and (size=='all' or r['size_cm']==size) and r[metric] is not None]
                    if values:
                        summary.append(dict(size_cm=size,model=label,metric=metric,n=len(values),
                                            mean=float(np.mean(values)),
                                            sd=float(np.std(values,ddof=1)) if len(values)>1 else None))
        write_csv(session/'trial_mean_sd.csv',summary)
        all_rows=[]
        for path in session.glob('trial_*/predictions.csv'):
            condition=json.loads((path.parent/'settings.json').read_text(encoding='utf-8'))['target_movement_s']
            with path.open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    all_rows.append(dict(target_s=condition,common_valid=r['common_valid']=='True',**{k:float(r[k]) for k in ['finger_width_mm',*KEYS]}))
        overall=score_rows(all_rows)
        write_csv(session/'overall_metrics.csv',overall);plot_scores(session/'overall_comparison',overall)
        return finished.demo_status,chart(finished.rows)

    def poll_save():
        nonlocal save_future,last_plot
        if save_future is None or not save_future.done():return
        try:
            message,last_plot=save_future.result();status.set(message)
        except Exception as exc:
            status.set(f'保存失败：{exc}；原始录像与 CSV 请保留。')
            import traceback;traceback.print_exc()
        finally:
            save_future=None
            for widget in controls:widget.config(state='normal')

    def stop():
        nonlocal trial,axis,origin,save_future
        if trial is not None:
            finished=trial;trial=None
            status.set('后台保存视频和结果中，摄像头预览继续；完成后可开始下一次。')
            save_future=save_executor.submit(save_finished,finished)
        engine.reset();axis=None;origin=None

    def start():
        nonlocal trial,axis,origin
        if trial is not None:return
        if save_future is not None:
            status.set('上一次正在后台保存，请稍候。');return
        if latest is None or not latest['valid'] or time.time()-latest['time']>.3:
            status.set('需要同时检测到手和物体。');return
        try:
            axis=None;origin=latest['a'].copy();engine.reset()
            metadata=dict(size_cm=engine.size,object_color=color,detection_settings_source=str(presets[engine.size][0]),mlp_samples=args.mlp_samples,lstm_samples=args.lstm_samples,recording_settings=settings,detection=detection.copy(),crop_margins_px=margins,
                model_directory=str(args.models.resolve()),target_movement_s=None,
                target_distance_mm=None,
                distance_definition='Euclidean MediaPipe landmark 5 to object centre',normalization='distance / first recorded valid distance',pixel_calibration=settings['pixel_calibration'],initial_object_center_xy=origin.tolist(),object_center_locked=locked is not None,
                common_frame_rule='Least-squares velocity from the trailing five frames; current-frame output',max_frame_gap_s=engine.gap,
                object_jump_reject_px=args.max_object_shift,units='mm')
            trial=LiveTrial(session,latest['shape'],args.fps,metadata)
            for widget in controls:widget.config(state='disabled')
            status.set('录制预测中；自然完成一次抓取后按 S 结束。')
        except Exception as exc:messagebox.showerror('无法开始',str(exc))

    def close():
        nonlocal closing
        closing=True
    for label,fn in [('开始一次 (N)',start),('结束并保存 (S)',stop),('退出 (Q)',close)]:tk.Button(body,text=label,command=fn).pack(fill='x',padx=20,pady=3)
    ui.protocol('WM_DELETE_WINDOW',close)
    def shortcut(event):
        if isinstance(ui.focus_get(),(tk.Entry,ttk.Entry)):return
        fn={'n':start,'s':stop,'q':close}.get(event.char.lower())
        if fn:fn()
    ui.bind('<Key>',shortcut)
    last_chart=0.;frame_id=0
    try:
        while not closing:
            began=time.perf_counter();ui.update_idletasks();ui.update()
            poll_save()
            if closing:break
            capture_start=time.perf_counter();ok,raw=cap.read();timestamp=time.time();capture_ms=(time.perf_counter()-capture_start)*1000
            frame_received = time.perf_counter()
            if not ok:raise RuntimeError('Camera read failed.')
            source_dimensions=(raw.shape[1],raw.shape[0])
            raw=crop_camera_frame(raw,margins)
            if (raw.shape[1],raw.shape[0])!=expected:raise RuntimeError(f'Camera cropped size {raw.shape[1]}x{raw.shape[0]} differs from model {expected}. No automatic resizing is applied.')
            if trial is None:
                try:
                    candidate={k:v.get() for k,v in values.items()}
                    if candidate['max_area']>0 and candidate['area']>=0 and all(0<=candidate[k]<=255 for k in ('v','s','color_s_min','color_v_min')):detection=candidate
                except (tk.TclError,ValueError):pass
            detection_start=time.perf_counter();thumb,index,landmarks=detect_fingers(raw,hands)
            (area,box),mask=detect_cube(raw,detection['v'],detection['s'],detection['area'],color=color,color_s_min=detection['color_s_min'],color_v_min=detection['color_v_min'],max_area=detection['max_area'])
            detection_ms=(time.perf_counter()-detection_start)*1000
            a=locked.copy() if locked is not None else np.array([box[0]+box[2]/2,box[1]+box[3]/2]) if box is not None else None
            c=np.array([landmarks.landmark[5].x*raw.shape[1],landmarks.landmark[5].y*raw.shape[0]]) if landmarks is not None else None
            aperture=float(np.linalg.norm(thumb-index))*engine.mm_per_px if thumb is not None and index is not None else np.nan
            valid=a is not None and c is not None and np.isfinite(aperture)
            reason='' if valid else 'missing hand/object'
            if valid and trial is not None and np.linalg.norm(a-origin)>args.max_object_shift:valid=False;reason='object centre jump'
            latest=dict(valid=valid,a=a,c=c,time=timestamp,shape=raw.shape)
            distance_mm = float(np.linalg.norm(a-c))*engine.mm_per_px if valid else np.nan
            distance_label.set(f'手–物距离 {distance_mm:.1f} mm' if np.isfinite(distance_mm)
                               else '手–物距离 — mm')
            display=raw.copy()
            if landmarks is not None:mp.solutions.drawing_utils.draw_landmarks(display,landmarks,mp.solutions.hands.HAND_CONNECTIONS)
            if box is not None:cv2.rectangle(display,(box[0],box[1]),(box[0]+box[2],box[1]+box[3]),(0,255,0),1)
            if a is not None:cv2.circle(display,tuple(a.astype(int)),4,(0,0,255),-1)
            if a is not None and c is not None:cv2.line(display,tuple(a.astype(int)),tuple(c.astype(int)),(0,255,255),1)
            measured = f'{aperture:.1f} mm' if np.isfinite(aperture) else '--'
            prediction=dict(zip(KEYS,[np.nan]*3));common=False;gap=False;latency=np.nan
            if trial is not None:
                inference_start=time.perf_counter();prediction,common,gap=engine.step(distance_mm,timestamp,frame_id);latency=(time.perf_counter()-inference_start)*1000
            if trial is not None:
                cv2.putText(display,f'REC | MCP {distance_mm:.1f} mm | infer {latency:.1f} ms',(10,display.shape[0]-16),0,.48,(0,0,255),1,cv2.LINE_AA)
                xy=lambda p: [float(p[0]),float(p[1])] if p is not None else [np.nan,np.nan]
                ax,ay=xy(a);cx,cy=xy(c);tx,ty=xy(thumb);ix,iy=xy(index)
                row=dict(t_camera=timestamp,source_frame=frame_id,valid=valid,invalid_reason=reason,
                    finger_width=aperture/engine.mm_per_px,finger_width_mm=aperture,mm_per_px=engine.mm_per_px,index_mcp_object_distance_mm=distance_mm,initial_distance_mm=engine.initial_distance,distance_over_initial=distance_mm/engine.initial_distance if engine.initial_distance else np.nan,
                    index_mcp_object_distance=float(np.linalg.norm(a-c)) if a is not None and c is not None else np.nan,
                    object_x=ax,object_y=ay,thumb_x=tx,thumb_y=ty,index_x=ix,index_y=iy,index_mcp_x=cx,index_mcp_y=cy,
                    common_valid=False,reset_on_gap=gap,inference_ms=np.nan,capture_ms=capture_ms,
                    detection_ms=detection_ms,processing_before_save_ms=(time.perf_counter()-began)*1000,
                    velocity_mm_s=np.nan,prediction_available_frame=np.nan,lookahead_ms=np.nan,
                    frame_received_to_prediction_ms=np.nan,
                    **dict.fromkeys(engine.last_timing,np.nan),**dict.fromkeys(KEYS,np.nan))
                result = {}
                saved_overlay = display.copy()
                if common:
                    result = dict(common_valid=True, inference_ms=latency,
                                  velocity_mm_s=engine.velocity_mm_s,
                                  prediction_available_frame=frame_id,
                                  lookahead_ms=0.0,
                                  frame_received_to_prediction_ms=(inference_start+latency/1000-frame_received)*1000,
                                  **engine.last_timing, **prediction)
                    for j, (name, key) in enumerate(zip(('Function', 'MLP', 'LSTM'), KEYS)):
                        cv2.putText(display, f'{name}: {prediction[key]:.1f} mm',
                                    (10, 48+j*23), 0, .47, (0, 255, 255), 1, cv2.LINE_AA)
                row.update(result)
                trial.write_frame(row, raw, saved_overlay)
                if time.perf_counter()-last_chart>.15:last_plot=chart(trial.rows);last_chart=time.perf_counter()
            preview = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask_option.get() else display
            measured_label = f'Measured aperture: {measured}'
            cv2.putText(preview, measured_label, (10, 25), 0, .55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(preview, measured_label, (10, 25), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow('Three-model camera | N start S stop Q quit', preview)
            cv2.imshow('Live aperture comparison',last_plot)
            key=cv2.waitKey(1)&255
            if key in (ord('n'),ord('N')):start()
            elif key in (ord('s'),ord('S')):stop()
            elif key in (ord('q'),ord('Q'),27):close()
            frame_id+=1
            delay=1/args.fps-(time.perf_counter()-began)
            if delay>0:time.sleep(delay)
    finally:
        try:stop()
        finally:
            cap.release();hands.close();cv2.destroyAllWindows()
            save_executor.shutdown(wait=True)
            if save_future is not None:
                try:save_future.result()
                except Exception as exc:print(f'Background save failed: {exc}',flush=True)
            ui.destroy()
    print('Saved session:',session)

if __name__ == '__main__':
    main()



