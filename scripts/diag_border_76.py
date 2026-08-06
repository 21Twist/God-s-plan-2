"""诊断外框检测：打印检测到的四边形角点 + 保存原图标注可视化。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import detect_outer_border, rectify_image


def main() -> None:
    path = "C:/Users/L8053/Desktop/CZUR/input/image_2026_08_03_10_13_76.jpg"
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]

    # 直接跑二值化 + 最大轮廓
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = sorted((cv2.contourArea(c) for c in contours), reverse=True)[:5]
    print(f"原图 {w}x{h} 轮廓数={len(contours)} 最大5面积: {[int(a) for a in areas]}")
    print(f"图像面积占比: {[f'{a/(w*h)*100:.1f}%' for a in areas]}")

    corners = detect_outer_border(img)
    print("detect_outer_border corners:", corners.round(0).tolist() if corners is not None else None)
    if corners is not None:
        # 可视化角点
        vis = img.copy()
        cv2.polylines(vis, [corners.astype(int)], True, (0, 0, 255), 5)
        cv2.imwrite("output/diag_76_corners.jpg", vis)
        print("角点图已保存: output/diag_76_corners.jpg")

    r = rectify_image(img)
    cv2.imwrite("output/diag_76_rectified.jpg", r.rectified)
    print("转正图已保存: output/diag_76_rectified.jpg")
    print(f"转正图 {r.rectified.shape[1]}x{r.rectified.shape[0]}")


if __name__ == "__main__":
    main()
