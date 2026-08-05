"""基于用户标注（物料编码格相对标题栏位置）生成全部真实图的 YOLO 标注。

标注源: C:\\Users\\L8053\\Desktop\\物料编码单元格.jpg（用户在 59 的 titlebar_mark.jpg 上画的红框/蓝框）
换算: 标注图(=转正图右下 ROI 缩放) → 转正图坐标系 → YOLO 归一化格式

输出:
  data/real/labels/<图名>.txt           YOLO 标注（转正图坐标系，类别 0）
  output/real_diag/labels/<图名>.jpg    转正图 + 标注框叠加（供人工确认）
  output/real_diag/labels/summary.json  原图坐标系标注
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.inverse import apply_matrix
from src.orientation.rectify import rectify_image

# ---- 从标注图换算的常量 ----
# ROI 起点（confirm_real.py 定义）: x0=0.45w, y0=0.48h, 尺寸 0.55w x 0.52h
ROI_X0, ROI_Y0, ROI_WR, ROI_HR = 0.45, 0.48, 0.55, 0.52
# 红框(物料格)在标注图上的归一化（read_mark.py 输出）
MARK_RED = dict(x1=0.7147, y1=0.7742, x2=0.9487, y2=0.8538)


def red_box_in_rectified(w: int, h: int):
    """物料格在转正图坐标系的像素矩形。"""
    x1 = (ROI_X0 + MARK_RED["x1"] * ROI_WR) * w
    x2 = (ROI_X0 + MARK_RED["x2"] * ROI_WR) * w
    y1 = (ROI_Y0 + MARK_RED["y1"] * ROI_HR) * h
    y2 = (ROI_Y0 + MARK_RED["y2"] * ROI_HR) * h
    return np.array([x1, y1, x2, y2], np.float64)


def to_yolo(xyxy, w, h):
    x1, y1, x2, y2 = xyxy
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main() -> None:
    lab_dir = "data/real/labels"
    vis_dir = "output/real_diag/labels"
    os.makedirs(lab_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    summary = {}
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        img = cv2.imread(f)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        name = os.path.splitext(os.path.basename(f))[0]

        xyxy_r = red_box_in_rectified(w, h)  # 转正图坐标系
        # 写 YOLO 标注（相对转正图）
        with open(os.path.join(lab_dir, f"{name}.txt"), "w") as fh:
            fh.write(to_yolo(xyxy_r, w, h) + "\n")
        # 可视化
        vis = r.rectified.copy()
        x1, y1, x2, y2 = xyxy_r.round().astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.imwrite(f"{vis_dir}/{name}.jpg", vis)
        # 原图坐标（逆映射）
        poly = apply_matrix(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64), r.inv_M)
        xyxy_o = [float(poly[:, 0].min()), float(poly[:, 1].min()),
                  float(poly[:, 0].max()), float(poly[:, 1].max())]
        summary[name] = {"rectified_xyxy": xyxy_r.round(1).tolist(),
                         "original_xyxy": [round(v, 1) for v in xyxy_o]}
        print(f"{name}: 转正图框={xyxy_r.round(0).astype(int).tolist()} "
              f"归一化=({xyxy_r[0]/w:.3f},{xyxy_r[1]/h:.3f},{xyxy_r[2]/w:.3f},{xyxy_r[3]/h:.3f})")
    with open(f"{vis_dir}/summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("labels written to data/real/labels/, 确认图在 output/real_diag/labels/")


if __name__ == "__main__":
    main()
