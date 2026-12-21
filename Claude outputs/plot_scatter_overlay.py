# 散点图 + 距离–开度叠加图
# 规则：两张图都从第5帧（行索引4）开始；叠加图 L0 = 第5帧距离
# 只读数据，不修改原文件；输出到 DATA_ROOT\Report\<时间戳>

# ================= 设置 =================
DATA_ROOT = r"C:\MineApp\Code\临时数据\participant1"
START_ROW = 4                      # 第5帧
SIZE_COLORS = {20: "#E58187", 30: "#70B0D4", 40: "#414141"}
EXCLUDE_DIRS = {"backup", "review_required", "report"}   # 路径中含这些文件夹名的跳过（不分大小写）
SCATTER_SIZE = 20
SCATTER_ALPHA = 1.0
LINE_WIDTH = 0.6
LINE_ALPHA = 0.15
OVERLAY_YLIM = (0, 120)            # 设为 None 自动
FONT_SIZE = 13
DPI = 300
# =======================================

import os, re, csv
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": FONT_SIZE, "svg.fonttype": "none"})


def size_from_path(path):
    """从路径里的文件夹名取尺寸：'20mm' -> 20；'2'/'3'/'4' -> 20/30/40"""
    parts = os.path.normpath(path).split(os.sep)
    for p in reversed(parts):
        m = re.fullmatch(r"(\d+)\s*mm", p, re.I)
        if m:
            return int(m.group(1))
    for p in reversed(parts):
        if p in ("2", "3", "4"):
            return int(p) * 10
    return None


def find_trials(root):
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d.lower() not in EXCLUDE_DIRS]
        if "camera.csv" in fns:
            mm = size_from_path(dp)
            if mm is not None:
                out.append((mm, dp))
    return sorted(out)


def main():
    out_dir = os.path.join(DATA_ROOT, "Report", "Scatter_Overlay_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=False)

    scatter, curves, anom = [], {}, []
    for mm, tdir in find_trials(DATA_ROOT):
        name = os.path.relpath(tdir, DATA_ROOT)
        df = pd.read_csv(os.path.join(tdir, "camera.csv"), encoding="utf-8-sig")
        N = len(df)
        if N <= START_ROW:
            anom.append((mm, name, f"仅 {N} 帧，未绘制"))
            continue
        t = df["t_camera"].to_numpy(float)
        L = df["index_mcp_object_distance_mm"].to_numpy(float)
        A = df["finger_width_mm"].to_numpy(float)
        ok = (df["valid"].to_numpy() == 1) & (df["index_mcp_distance_valid"].to_numpy() == 1) \
             & np.isfinite(L) & np.isfinite(A)
        if not (ok[START_ROW] and L[START_ROW] > 0):
            anom.append((mm, name, "第5帧距离无效，未绘制"))
            continue

        L0 = L[START_ROW]
        dur = t[-1] - t[START_ROW]
        scatter.append((mm, name, N, round(dur, 4), round(L0, 3)))

        ok[:START_ROW] = False
        x = np.where(ok, L / L0, np.nan)
        y = np.where(ok, A, np.nan)
        curves.setdefault(mm, []).append((x[START_ROW:], y[START_ROW:]))
        nbad = (N - START_ROW) - int(ok.sum())
        if nbad > 0:
            anom.append((mm, name, f"第5帧后有 {nbad} 个无效帧（曲线断开）"))

    sizes = sorted(set(m for m, *_ in scatter))
    color = lambda mm: SIZE_COLORS.get(mm, "#000000")

    # ---------- 散点图 ----------
    fig, ax = plt.subplots(figsize=(7, 5))
    for mm in sizes:
        pts = [(d, l) for m, _, _, d, l in scatter if m == mm]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=SCATTER_SIZE, c=color(mm),
                   alpha=SCATTER_ALPHA, linewidths=0, label=f"{mm} mm (n={len(pts)})")
    ax.set_xlabel("Trial duration (s)")
    ax.set_ylabel("Initial hand–object distance (mm)")
    ax.grid(True, color="#DDDDDD", alpha=0.6, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"scatter_duration_vs_initial_distance.{ext}"), dpi=DPI, facecolor="white")
    plt.close(fig)

    # ---------- 叠加图 ----------
    fig, ax = plt.subplots(figsize=(7, 5))
    for mm in sizes:
        for x, y in curves.get(mm, []):
            ax.plot(x, y, color=color(mm), lw=LINE_WIDTH, alpha=LINE_ALPHA)
        ax.plot([], [], color=color(mm), lw=2, label=f"{mm} mm (n={len(curves.get(mm, []))})")
    ax.set_xlabel("Normalized distance $L/L_0$")
    ax.set_ylabel("Grip aperture d (mm)")
    if OVERLAY_YLIM:
        ax.set_ylim(*OVERLAY_YLIM)
    ax.grid(True, color="#DDDDDD", alpha=0.6, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"overlay_distance_aperture.{ext}"), dpi=DPI, facecolor="white")
    plt.close(fig)

    # ---------- CSV ----------
    with open(os.path.join(out_dir, "scatter_points.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["size_mm", "trial", "n_frames", "duration_s", "initial_distance_mm"])
        w.writerows(scatter)
    with open(os.path.join(out_dir, "anomalies.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["size_mm", "trial", "issue"])
        w.writerows(anom)

    print("输出:", out_dir)
    for mm in sizes:
        print(f"{mm} mm: 散点 {sum(1 for s in scatter if s[0] == mm)}，叠加 {len(curves.get(mm, []))}")
    print("异常/提示:", len(anom))


if __name__ == "__main__":
    main()
