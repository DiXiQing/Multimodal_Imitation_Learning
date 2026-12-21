# -*- coding: utf-8 -*-
"""
检查 participant1/offline 是否已还原成原始数据（全部 trial）
  对照源：Data/1101_D 里同名 trial 的 camera.csv / segment.json
  只读，不改任何文件；结果打印并存成 check_restore_result.csv
"""
# ===================== 可修改设置 =====================
TARGET_DIR = r"C:\MineApp\Code\临时数据\participant1\offline"
REF_DIR    = r"C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1101_D"
SIZES      = ["20mm", "30mm", "40mm"]
OUT_CSV    = r"C:\MineApp\Code\临时数据\participant1\check_restore_result.csv"
# ====================================================
import os, json, glob, filecmp
import numpy as np
import pandas as pd


def info(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    t = d.segment_elapsed_s.values
    return dict(rows=len(d), total=t[-1], dur=t[-1] - t[4],
                d0=d.index_mcp_object_distance_mm.iloc[0])


def main():
    rows = []
    for sz in SIZES:
        for trial_dir in sorted(glob.glob(os.path.join(TARGET_DIR, sz, "*"))):
            if not os.path.isdir(trial_dir):
                continue
            tr = os.path.basename(trial_dir)
            cam = os.path.join(trial_dir, "camera.csv")
            seg = os.path.join(trial_dir, "segment.json")
            ref_cam = os.path.join(REF_DIR, sz, tr, "camera.csv")
            ref_seg = os.path.join(REF_DIR, sz, tr, "segment.json")
            r = dict(size=sz, trial=tr, has_camera=os.path.exists(cam), has_segment=os.path.exists(seg),
                     has_ref=os.path.exists(ref_cam))
            if r["has_camera"]:
                a = info(cam); r.update({k: a[k] for k in a})
            if r["has_camera"] and r["has_ref"]:
                b = info(ref_cam)
                r["ref_rows"], r["ref_dur"] = b["rows"], b["dur"]
                r["camera_same_as_ref"] = filecmp.cmp(cam, ref_cam, shallow=False)
            if r["has_segment"]:
                s = json.load(open(seg, encoding="utf-8"))
                r["seg_frames"] = s.get("frames"); r["seg_pre"] = s.get("pre_action_frames")
                r["seg_duration_s"] = s.get("duration_s")
                if r["has_camera"]:
                    r["seg_matches_camera"] = (s.get("frames") == r["rows"]
                                               and abs(s.get("duration_s", -1) - r["total"]) < 1e-6)
                if os.path.exists(ref_seg):
                    r["segment_same_as_ref"] = filecmp.cmp(seg, ref_seg, shallow=False)
            rows.append(r)
    v = pd.DataFrame(rows)
    v.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"trial 数: {len(v)}   " + "  ".join(f"{k}={n}" for k, n in v.groupby('size').size().items()))
    print(f"缺 camera.csv: {(~v.has_camera).sum()}   缺 segment.json: {(~v.has_segment).sum()}   "
          f"1101_D 里找不到: {(~v.has_ref).sum()}")
    if "camera_same_as_ref" in v:
        same = v.camera_same_as_ref == True
        print(f"camera.csv 与 1101_D 完全相同: {same.sum()}   不同: {(v.has_ref & ~same).sum()}")
    if "segment_same_as_ref" in v:
        print(f"segment.json 与 1101_D 完全相同: {(v.segment_same_as_ref == True).sum()}")
    if "seg_matches_camera" in v:
        print(f"segment.json 的 frames/duration_s 与 camera.csv 对不上: {(v.seg_matches_camera == False).sum()}")
    print(f"pre_action_frames != 10（疑似压缩后补的 segment.json）: {(v.seg_pre.notna() & (v.seg_pre != 10)).sum()}")
    print(f"duration(末帧−第5帧) 范围: {v.dur.min():.3f} – {v.dur.max():.3f} s   "
          f"（原始数据约 1.6–3.5 s；明显偏短 = 还是压缩过的）")

    diff = v[(v.get("camera_same_as_ref") == False) | (v.seg_pre.notna() & (v.seg_pre != 10))]
    if len(diff):
        print("\n与 1101_D 不同 / 疑似未还原的 trial：")
        print(diff[["size", "trial", "rows", "ref_rows", "dur", "ref_dur", "seg_pre"]]
              .round(3).to_string(index=False))
    print("\n明细已存:", OUT_CSV)


if __name__ == "__main__":
    main()
