# 1206Yang: duration vs initial distance scatter + distance-aperture overlays
# Read-only. Settings below.
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_ROOT = r'C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1206Yang'
OUT = r'C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1206Yang\Report\Scatter_Overlay_1206Yang_20261218_1225'
SIZES = [('2', 20, '#E8619A'), ('3', 30, '#1F5FBF'), ('4', 40, '#808080')]
EXCLUDE = {'backup', 'review_required'}
START_ROW = 4          # 5th frame (0-based row 4)
DPI = 300
L_COL, D_COL = 'index_mcp_object_distance_mm', 'finger_width_mm'

plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 11, 'svg.fonttype': 'none',
                     'axes.edgecolor': '#333333', 'axes.linewidth': 0.8})

def source_of(name):
    if name.startswith('trial_20261210_'): return 'Simulated_40mm_20261210'
    if name.startswith('trial_20261207_'): return 'recording_20261207'
    return 'recording_20261205'

def is_excluded(n):
    low = n.lower()
    return low in EXCLUDE or 'backup' in low or 'review' in low or 'report' in low or 'copy' in low or '副本' in n

scatter, inc, anom, curves = [], [], [], {}
for d, mm, col in SIZES:
    curves[mm] = []
    for n in sorted(os.listdir(f'{DATA_ROOT}/{d}')):
        p = f'{DATA_ROOT}/{d}/{n}'
        if not os.path.isdir(p) or is_excluded(n): continue
        f = f'{p}/camera.csv'
        if not os.path.exists(f):
            anom.append(dict(size_mm=mm, trial=n, plot='both', issue='无 camera.csv，未纳入')); continue
        df = pd.read_csv(f)
        t = df['t_camera'].to_numpy(float); L = df[L_COL].to_numpy(float); A = df[D_COL].to_numpy(float)
        ok = (df['valid'] == 1).to_numpy() & (df['index_mcp_distance_valid'] == 1).to_numpy() & np.isfinite(L) & np.isfinite(A)
        N = len(df)
        if np.any(np.diff(t) <= 0):
            anom.append(dict(size_mm=mm, trial=n, plot='info', issue='t_camera 非严格递增（按原始行序绘制）'))
        rec = dict(size_mm=mm, trial=n, source=source_of(n), n_frames=N, n_valid=int(ok.sum()))
        # ---- scatter
        sc_ok = False
        if N < 5:
            anom.append(dict(size_mm=mm, trial=n, plot='scatter', issue=f'仅 {N} 帧（<5），散点图未纳入'))
        else:
            L4ok = bool((df['valid'].iloc[4] == 1) and (df['index_mcp_distance_valid'].iloc[4] == 1) and np.isfinite(L[4]) and L[4] > 0)
            if not L4ok:
                anom.append(dict(size_mm=mm, trial=n, plot='scatter', issue=f'第5帧距离无效（valid={df["valid"].iloc[4]}, index_mcp_distance_valid={df["index_mcp_distance_valid"].iloc[4]}, L={L[4]}），散点图未纳入'))
            else:
                dur = t[-1] - t[START_ROW]
                scatter.append(dict(size_mm=mm, trial=n, source=rec['source'], n_frames=N,
                                    frame5_row=4, frame5_frame=int(df['frame'].iloc[4]),
                                    duration_s=round(dur, 4), initial_distance_mm=round(L[4], 3)))
                sc_ok = True
                if not (250 <= L[4] <= 350): anom.append(dict(size_mm=mm, trial=n, plot='info', issue=f'初始距离 {L[4]:.1f} mm 超出 250–350 mm（已绘制）'))
                if not (1 <= dur <= 3): anom.append(dict(size_mm=mm, trial=n, plot='info', issue=f'时长 {dur:.3f} s 超出 1–3 s（已绘制）'))
        rec['in_scatter'] = sc_ok
        # ---- overlay
        ov_ok = False
        if ok.sum() == 0:
            anom.append(dict(size_mm=mm, trial=n, plot='overlay', issue='无有效帧，叠加图未绘制'))
        else:
            r0 = int(np.argmax(ok)); L0 = L[r0]
            if not L0 > 0:
                anom.append(dict(size_mm=mm, trial=n, plot='overlay', issue=f'L0={L0}≤0，叠加图未绘制'))
            else:
                x = np.where(ok, L / L0, np.nan); y = np.where(ok, A, np.nan)
                curves[mm].append((x, y)); ov_ok = True
                rec.update(L0_row=r0, L0_frame=int(df['frame'].iloc[r0]), L0_mm=round(L0, 3),
                           x_min=round(np.nanmin(x), 4), x_max=round(np.nanmax(x), 4),
                           d_min_mm=round(np.nanmin(y), 2), d_max_mm=round(np.nanmax(y), 2))
                if N - ok.sum() > 0: anom.append(dict(size_mm=mm, trial=n, plot='overlay', issue=f'含 {N-int(ok.sum())} 个无效帧（曲线断开）'))
                if r0 != 0: anom.append(dict(size_mm=mm, trial=n, plot='overlay', issue=f'首帧无效，L0 取第 {r0} 行'))
                if rec['x_max'] > 1.05: anom.append(dict(size_mm=mm, trial=n, plot='info', issue=f'L/L0 最大 {rec["x_max"]}（>1.05，已绘制）'))
        rec['in_overlay'] = ov_ok
        sc = sorted(set(df['size_cm'].dropna().unique().tolist())) if 'size_cm' in df else []
        if sc and sc != [mm / 10]: anom.append(dict(size_mm=mm, trial=n, plot='info', issue=f'csv 中 size_cm={sc}'))
        inc.append(rec)

S = pd.DataFrame(scatter)
S.to_csv(f'{OUT}/scatter_points.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(inc).to_csv(f'{OUT}/included_trials.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(anom, columns=['size_mm', 'trial', 'plot', 'issue']).to_csv(f'{OUT}/anomalies.csv', index=False, encoding='utf-8-sig')

def style(ax, fig):
    ax.grid(True, color='#DDDDDD', lw=0.6); ax.set_axisbelow(True)
    ax.set_facecolor('white'); fig.patch.set_facecolor('white')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)

def save(fig, name):
    fig.tight_layout(); fig.savefig(f'{OUT}/{name}.png', dpi=DPI); fig.savefig(f'{OUT}/{name}.svg'); plt.close(fig)

# scatter
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for d, mm, col in SIZES:
    s = S[S.size_mm == mm]
    ax.scatter(s.duration_s, s.initial_distance_mm, s=16, color=col, alpha=0.7, edgecolors='none', label=f'{mm} mm (n = {len(s)})')
ax.set_xlabel('Trial duration (s)'); ax.set_ylabel('Initial hand-object distance (mm)')
style(ax, fig); ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.2)
save(fig, 'scatter_duration_vs_initial_distance')

# overlays (shared axes)
allx = np.concatenate([c[0] for v in curves.values() for c in v]); ally = np.concatenate([c[1] for v in curves.values() for c in v])
def lim(a, pad):
    lo, hi = np.nanmin(a), np.nanmax(a); p = (hi - lo) * pad; return lo - p, hi + p
XL, YL = lim(allx, 0.02), lim(ally, 0.03)
def draw(sel, name):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for d, mm, col in SIZES:
        if mm not in sel: continue
        for x, y in curves[mm]:
            ax.plot(x, y, color=col, lw=0.6, alpha=0.2 if len(sel) > 1 else 0.3)
        ax.plot([], [], color=col, lw=1.8, label=f'{mm} mm (n = {len(curves[mm])})')
    ax.set_xlabel('Normalized distance $L/L_0$'); ax.set_ylabel('Grip aperture $d$ (mm)')
    ax.set_xlim(*XL); ax.set_ylim(*YL); style(ax, fig); ax.legend(frameon=False, loc='upper right')
    save(fig, name)
draw([20, 30, 40], 'overlay_all')
for d, mm, col in SIZES: draw([mm], f'overlay_{mm}mm')

print('scatter n:', S.groupby('size_mm').size().to_dict())
print('overlay n:', {k: len(v) for k, v in curves.items()})
print('anomalies:', len(anom)); print(pd.DataFrame(anom).groupby(['plot']).size().to_dict() if anom else {})
print('dur range', S.duration_s.min(), S.duration_s.max(), 'dist range', S.initial_distance_mm.min(), S.initial_distance_mm.max())
print('XL', XL, 'YL', YL)
