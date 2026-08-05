"""调试：外框检测 + 四角小块密度分析。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import apply_points_M, detect_outer_border, rectify_image


def corner_block_densities(img: np.ndarray):
    """4 个内角小块（占 18% 宽高）的黑密度 [tl, tr, br, bl]。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < 100).astype(np.uint8)
    h, w = dark.shape
    bw, bh = int(w * 0.18), int(h * 0.18)
    qs = [dark[0:bh, 0:bw], dark[0:bh, w - bw:w], dark[h - bh:h, w - bw:w], dark[h - bh:h, 0:bw]]
    return [float(q.mean()) for q in qs]


def main() -> None:
    annos = json.load(open("data/rotated/annotations.json", encoding="utf-8"))
    for a in annos:
        img = cv2.imread(os.path.join("data/rotated", a["image"]))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = detect_outer_border(img)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        c = apply_points_M(r.corners, r.M) if r.corners is not None else None
        rect_corners = "OK" if (c is not None and ((c[2] - c[0]) < np.array([w, h]) * 1.05).all()) else "?"
        print(f"{a['image']} ang={a['angle_deg']:6.1f} 原图{w}x{h if False else img.shape[1]}x{img.shape[0]} "
              f"dark={float((gray<100).mean()):.4f} corners={corners.shape if corners is not None else None} "
              f"rect={r.rectified.shape[:2]} 角块={[f'{v:.3f}' for v in corner_block_densities(r.rectified)]}")


if __name__ == "__main__":
    main()
