"""调试：检查 detect_outer_border 各步骤的实际输出。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np


def main() -> None:
    img = cv2.imread(os.path.join("data/rotated", "00000.jpg"))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print("n contours:", len(contours))
    areas = sorted((cv2.contourArea(c) for c in contours), reverse=True)[:3]
    print("top areas:", areas)
    c = max(contours, key=cv2.contourArea)
    print("max contour pts:", len(c))
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.05, 0.03, 0.02, 0.01):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        print(f"eps={eps}: n={len(a)}")
        if len(a) == 4:
            print("  pts:", a[:, 0].round(1).tolist())
    rect = cv2.minAreaRect(c)
    print("minAreaRect:", rect)
    bp = cv2.boxPoints(rect)
    print("boxPoints:", bp.round(1).tolist())
    cx, cy = bp.mean(axis=0)
    print("centroid:", cx, cy)
    print("left:", (bp[:, 0] < cx).tolist(), "up:", (bp[:, 1] < cy).tolist())


if __name__ == "__main__":
    main()
