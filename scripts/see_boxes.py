"""查看真实图上模型检测框落在转正图的什么位置（含相对标题栏区域）。"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from src.orientation.rectify import rectify_image
from src.yolo_utils.inference import MaterialCodeDetector


def main() -> None:
    weights = sys.argv[1] if len(sys.argv) > 1 else "weights/matcode_real_best.pt"
    det = MaterialCodeDetector(weights, conf=0.02)  # 降低阈值看所有候选
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        img = cv2.imread(f)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        raw = det.predict(r.rectified)
        name = os.path.splitext(os.path.basename(f))[0]
        print(f"{name}: 转正图 {w}x{h}")
        for d in raw:
            x1, y1, x2, y2 = d["xyxy"]
            print(f"  conf={d['conf']:.2f} 框=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
                  f"归一化=({x1 / w:.2f},{y1 / h:.2f},{x2 / w:.2f},{y2 / h:.2f}) "
                  f"中心=({(x1 + x2) / 2 / w:.2f},{(y1 + y2) / 2 / h:.2f})")


if __name__ == "__main__":
    main()
