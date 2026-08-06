"""对比正常图与未检出图的轮廓面积分布。"""
import sys

import cv2
import numpy as np

BASE = "C:/Users/L8053/Desktop/CZUR/input/"


def main() -> None:
    for name in ["image_2026_08_03_10_13_73.jpg", "image_2026_08_03_10_13_76.jpg"]:
        img = cv2.imread(BASE + name)
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = sorted((cv2.contourArea(c) for c in contours), reverse=True)[:3]
        print(f"{name}: {w}x{h} 轮廓数={len(contours)} 最大3面积占比: "
              f"{[f'{a / (w * h) * 100:.1f}%' for a in areas]}")


if __name__ == "__main__":
    main()
