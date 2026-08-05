"""端到端评估：对 data/rotated 全量跑管线，检测框与真值求 IoU。

用法: python scripts/eval_e2e.py [--data data/rotated] [--weights weights/matcode_best.pt]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.inverse import map_detections
from src.orientation.rectify import rectify_image
from src.postprocess import filter_detections
from src.yolo_utils.inference import MaterialCodeDetector


def iou(a, b):
    a1, a2 = a[:2], a[2:]
    b1, b2 = b[:2], b[2:]
    ix = max(0, min(a2[0], b2[0]) - max(a1[0], b1[0]))
    iy = max(0, min(a2[1], b2[1]) - max(a1[1], b1[1]))
    inter = ix * iy
    aa = (a2[0] - a1[0]) * (a2[1] - a1[1])
    bb = (b2[0] - b1[0]) * (b2[1] - b1[1])
    return inter / (aa + bb - inter + 1e-9)


def main() -> None:
    data = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "data/rotated"
    weights = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else "weights/matcode_best.pt"
    annos = json.load(open(os.path.join(data, "annotations.json"), encoding="utf-8"))
    det = MaterialCodeDetector(weights)
    ious, dets_found, fails = [], 0, []
    t_all = 0.0
    for a in annos:
        img = cv2.imread(os.path.join(data, a["image"]))
        t0 = time.perf_counter()
        r = rectify_image(img)
        raw = det.predict(r.rectified)
        dets = filter_detections(raw, *r.rectified.shape[:2])  # (H, W) = (img_h, img_w)
        dets = map_detections(dets, r.inv_M)
        t_all += time.perf_counter() - t0
        gt = np.array(a["mat_xyxy"], np.float64)
        if dets:
            best = max(dets, key=lambda d: d["conf"])
            v = iou(best["orig_xyxy"], gt)
            ious.append(v)
            if v >= 0.5:
                dets_found += 1
            else:
                fails.append((a["image"], round(v, 3), a["angle_deg"]))
        else:
            fails.append((a["image"], 0.0, a["angle_deg"]))

    n = len(annos)
    print(f"共 {n} 张 | 检测率(IoU>=0.5): {dets_found}/{n} = {dets_found / n:.1%}")
    if ious:
        print(f"IoU 均值: {np.mean(ious):.3f} | 中位: {np.median(ious):.3f} | 最小: {np.min(ious):.3f}")
    print(f"平均耗时(含转正+推理): {t_all / n * 1000:.1f} ms/张")
    if fails:
        print("失败样例(前10):", fails[:10])


if __name__ == "__main__":
    main()
