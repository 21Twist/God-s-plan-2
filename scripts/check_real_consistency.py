"""验证全部真实图的转正与当前模型检出（模板一致性检查）。"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from src.orientation.rectify import rectify_image
from src.yolo_utils.inference import MaterialCodeDetector


def main() -> None:
    det = MaterialCodeDetector("weights/matcode_real2_best.pt")
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        tag = f.split("_")[-1].split(".")[0]
        img = cv2.imread(f)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        raw = det.predict(r.rectified)
        best = max(raw, key=lambda d: d["conf"]) if raw else None
        if best is not None:
            x1, y1, x2, y2 = best["xyxy"]
            print(f"{tag}: rectify_ok={r.success} k={r.orient_k} conf={best['conf']:.2f} "
                  f"框=({x1 / w:.2f},{y1 / h:.2f},{x2 / w:.2f},{y2 / h:.2f})")
        else:
            print(f"{tag}: rectify_ok={r.success} k={r.orient_k} 未检出")


if __name__ == "__main__":
    main()
