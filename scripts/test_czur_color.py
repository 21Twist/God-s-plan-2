"""对比黑白/彩色拍照图的检测效果。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import rectify_image
from src.yolo_utils.inference import MaterialCodeDetector
from src.czur_client import CZURClient

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()


def analyze(img, tag):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = float((gray < 100).mean())
    print(f"{tag}: {w}x{h} 黑占比={dark:.3f}")
    r = rectify_image(img)
    print(f"  转正: ok={r.success} k={r.orient_k}")
    det = MaterialCodeDetector("weights/matcode_real3_best.pt", conf=0.02)
    raw = det.predict(r.rectified)
    best = max(raw, key=lambda d: d["conf"]) if raw else None
    if best:
        x1, y1, x2, y2 = best["xyxy"]
        W, H = r.rectified.shape[:2]
        print(f"  YOLO best conf={best['conf']:.3f} 位置=({x1/W:.2f},{y1/H:.2f},{x2/W:.2f},{y2/H:.2f})")
    else:
        print("  YOLO 无响应")


def main() -> None:
    # 1) 分析已有黑白图
    img3 = cv2.imread("output/czur_capture_3.jpg")
    if img3 is not None:
        analyze(img3, "黑白图(已有)")

    # 2) 重拍一张彩色对比
    out = os.path.abspath("output/czur_capture_color.jpg")
    if os.path.exists(out):
        os.remove(out)
    c = CZURClient(timeout=30)
    try:
        c.connect_all()
        print("initialize:", c.initialize(LICENSE))
        print("open_device:", c.open_device(index=0))
        resp = c.grab_image(filename=out, color=0, dpi=0, quality=75,
                            attempts=6, wait_s=2.0)
        print("彩色抓图:", resp)
        import time
        for _ in range(20):
            if os.path.exists(out) and os.path.getsize(out) > 0:
                break
            time.sleep(0.5)
        img = cv2.imread(out)
        if img is not None:
            analyze(img, "彩色图(新拍)")
    finally:
        c.close()


if __name__ == "__main__":
    main()
