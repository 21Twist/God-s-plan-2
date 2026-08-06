"""测试灰度模式（color=2）拍照 + 检测。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.czur_client import CZURClient
from src.orientation.rectify import rectify_image
from src.yolo_utils.inference import MaterialCodeDetector

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    out = os.path.abspath("output/czur_gray.jpg")
    if os.path.exists(out):
        os.remove(out)
    c = CZURClient(timeout=30)
    try:
        c.connect_all()
        print("initialize:", c.initialize(LICENSE))
        print("open_device:", c.open_device(index=0))
        resp = c.grab_image(filename=out, color=2, dpi=0, quality=75,
                            compress=1, attempts=8, wait_s=2.0)
        print("灰度抓图:", resp)
        for _ in range(20):
            if os.path.exists(out) and os.path.getsize(out) > 0:
                break
            time.sleep(0.5)
    finally:
        c.close()

    img = imread_unicode(out) if os.path.exists(out) else None
    if img is None:
        print("文件未生成")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"灰度图: {img.shape} 黑占比={float((gray < 100).mean()):.3f}")

    r = rectify_image(img)
    h, w = r.rectified.shape[:2]
    print(f"转正: ok={r.success} k={r.orient_k} {w}x{h}")
    det = MaterialCodeDetector("weights/matcode_real3_best.pt", conf=0.02)
    raw = det.predict(r.rectified)
    best = max(raw, key=lambda d: d["conf"]) if raw else None
    if best:
        x1, y1, x2, y2 = best["xyxy"]
        print(f"YOLO best conf={best['conf']:.3f} 归一化=({x1/w:.2f},{y1/h:.2f},{x2/w:.2f},{y2/h:.2f})")
    else:
        print("YOLO 无响应")


if __name__ == "__main__":
    main()
