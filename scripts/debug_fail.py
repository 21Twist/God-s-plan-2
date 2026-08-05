"""调试：失败样例的 rect1 角块密度 vs 真值框映射位置。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import (_corner_densities, apply_points_M,
                                     detect_orientation_k, detect_outer_border)


def main() -> None:
    annos = json.load(open("data/rotated/annotations.json", encoding="utf-8"))
    for a in annos:
        name = a["image"]
        if name not in ("00002.jpg", "00018.jpg", "00012.jpg"):
            continue
        img = cv2.imread(os.path.join("data/rotated", name))
        corners = detect_outer_border(img)
        p0, p1, p2, p3 = corners
        e01 = float(np.linalg.norm(p1 - p0))
        e23 = float(np.linalg.norm(p3 - p2))
        e12 = float(np.linalg.norm(p2 - p1))
        e30 = float(np.linalg.norm(p0 - p3))
        W = int(round(max(e01, e23))) + 40
        H = int(round(max(e12, e30))) + 40
        pad = 20
        src = np.array([p0, p1, p2, p3], np.float32)
        # 环方向
        s = 0.0
        for i in range(4):
            q0, q1 = src[i], src[(i + 1) % 4]
            s += q0[0] * q1[1] - q0[1] * q1[0]
        cw = s < 0
        if cw:
            dst = np.array([[pad, H - 1 - pad], [pad, pad], [W - 1 - pad, pad], [W - 1 - pad, H - 1 - pad]], np.float32)
        else:
            dst = np.array([[pad, pad], [W - 1 - pad, pad], [W - 1 - pad, H - 1 - pad], [pad, H - 1 - pad]], np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        rect1 = cv2.warpPerspective(img, M, (W, H), borderValue=(255, 255, 255))
        poly = np.array(a["mat_poly"], np.float32)
        fwd = apply_points_M(poly, M)
        fx1, fy1 = fwd.min(axis=0)
        print(f"{name}: rect1={W}x{H} k={detect_orientation_k(rect1)} "
              f"corner_dens={[round(v,3) for v in _corner_densities(rect1)]} "
              f"gt_in_rect1=({fx1/W:.2f},{fy1/H:.2f})")


if __name__ == "__main__":
    main()
