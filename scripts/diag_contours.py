"""诊断 76 号图轮廓几何：bbox / 面积 / 近似多边形点数 / 是否为环。"""
import sys

import cv2
import numpy as np

BASE = "C:/Users/L8053/Desktop/CZUR/input/"


def main() -> None:
    img = cv2.imread(BASE + "image_2026_08_03_10_13_76.jpg")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # 含内外轮廓
    infos = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, bw_, bh_ = cv2.boundingRect(c)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        infos.append((area, x, y, bw_, bh_, len(approx)))
    infos.sort(reverse=True)
    for area, x, y, bw_, bh_, npts in infos[:8]:
        print(f"面积={area:>10.0f} ({area/(w*h)*100:5.1f}%) bbox=({x},{y},{bw_},{bh_}) "
              f"占比=({bw_/w*100:.0f}%x{bh_/h*100:.0f}%) 近似点数={npts}")


if __name__ == "__main__":
    main()
