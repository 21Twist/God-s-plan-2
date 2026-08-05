"""真实图端到端评估：检测框 vs 模板换算真值（原图坐标 IoU）。

用法: python scripts/eval_real.py [--weights weights/matcode_real3_best.pt]
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.inverse import apply_matrix, map_detections
from src.orientation.rectify import rectify_image
from src.postprocess import filter_detections
from src.yolo_utils.inference import MaterialCodeDetector

# 与 gen_labels.py 相同的模板换算
ROI_X0, ROI_Y0, ROI_WR, ROI_HR = 0.45, 0.48, 0.55, 0.52
MARK_RED = dict(x1=0.7147, y1=0.7742, x2=0.9487, y2=0.8538)


def iou(a, b):
    a1, a2 = a[:2], a[2:]
    b1, b2 = b[:2], b[2:]
    ix = max(0, min(a2[0], b2[0]) - max(a1[0], b1[0]))
    iy = max(0, min(a2[1], b2[1]) - max(a1[1], b1[1]))
    inter = ix * iy
    aa = (a2[0] - a1[0]) * (a2[1] - a1[1])
    bb = (b2[0] - b1[0]) * (b2[1] - b1[1])
    return inter / (aa + bb - inter + 1e-9)


def gt_box(r, w, h):
    x1 = (ROI_X0 + MARK_RED["x1"] * ROI_WR) * w
    x2 = (ROI_X0 + MARK_RED["x2"] * ROI_WR) * w
    y1 = (ROI_Y0 + MARK_RED["y1"] * ROI_HR) * h
    y2 = (ROI_Y0 + MARK_RED["y2"] * ROI_HR) * h
    poly = apply_matrix(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64), r.inv_M)
    return np.array([poly[:, 0].min(), poly[:, 1].min(),
                     poly[:, 0].max(), poly[:, 1].max()], np.float64)


def main() -> None:
    weights = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else "weights/matcode_real3_best.pt"
    det = MaterialCodeDetector(weights)
    ious, ok = [], 0
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        img = cv2.imread(f)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        name = os.path.basename(f)
        raw = det.predict(r.rectified)
        dets = filter_detections(raw, *r.rectified.shape[:2])
        dets = map_detections(dets, r.inv_M)
        gt = gt_box(r, w, h)
        if dets:
            best = max(dets, key=lambda d: d["conf"])
            v = iou(best["orig_xyxy"], gt)
            ious.append(v)
            ok += v >= 0.5
            print(f"{name}: conf={best['conf']:.2f} IoU={v:.3f}")
        else:
            ious.append(0.0)
            print(f"{name}: 未检出 IoU=0")
    n = len(ious)
    print(f"\n检测率(IoU>=0.5): {ok}/{n} = {ok / n:.1%} | IoU 均值: {np.mean(ious):.3f} | 最小: {np.min(ious):.3f}")


if __name__ == "__main__":
    main()
