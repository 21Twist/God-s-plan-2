"""生成供人工确认的图：
1. 转正图 + 模型候选框叠加（低置信度也画，标注 conf）
2. 标题栏高清 ROI（右下 55% x 52%）
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from src.orientation.rectify import rectify_image
from src.yolo_utils.inference import MaterialCodeDetector


def main() -> None:
    det = MaterialCodeDetector("weights/matcode_best.pt", conf=0.08)
    out_dir = "output/real_diag/confirm"
    os.makedirs(out_dir, exist_ok=True)
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        img = cv2.imread(f)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        name = os.path.splitext(os.path.basename(f))[0]
        # 1) 转正图 + 候选框
        vis = r.rectified.copy()
        raw = det.predict(r.rectified)
        for d in raw:
            x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{d['conf']:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(f"{out_dir}/{name}_boxes.jpg", vis)
        # 2) 标题栏高清 ROI（右下 55% x 52%）
        roi = r.rectified[int(h * 0.48):, int(w * 0.45):]
        cv2.imwrite(f"{out_dir}/{name}_titlebar.jpg", roi)
        print(f"{name}: wrote boxes + titlebar (roi {roi.shape[1]}x{roi.shape[0]})")
    print("OK")


if __name__ == "__main__":
    main()
