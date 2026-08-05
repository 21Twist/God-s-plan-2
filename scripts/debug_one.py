"""调试：单张逐步验证变换与方向判别（00003）。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import (_corner_densities, apply_points_M,
                                     detect_orientation_k, detect_outer_border,
                                     rectify_image)


def main() -> None:
    name = "00003.jpg"
    a = [x for x in json.load(open("data/rotated/annotations.json", encoding="utf-8")) if x["image"] == name][0]
    img = cv2.imread(os.path.join("data/rotated", name))
    print("img:", img.shape)
    poly = np.array(a["mat_poly"], np.float32)
    print("gt_poly:", poly.round(1).tolist())

    corners = detect_outer_border(img)
    print("corners:", corners.round(1).tolist() if corners is not None else None)

    r = rectify_image(img)
    print("r.M:\n", np.round(r.M, 3))
    print("rectified:", r.rectified.shape, "k:", r.orient_k)

    # 手动重建 rect1
    tl, tr, br, bl = corners
    w1, w2 = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    h1, h2 = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    W = int(round(max(w1, w2))) + 40
    H = int(round(max(h1, h2))) + 40
    pad = 20
    dst = np.array([[pad, pad], [W - 1 - pad, pad], [W - 1 - pad, H - 1 - pad], [pad, H - 1 - pad]], np.float32)
    M_p = cv2.getPerspectiveTransform(corners, dst)
    rect1 = cv2.warpPerspective(img, M_p, (W, H), borderValue=(255, 255, 255))
    print("rect1:", rect1.shape)
    d1 = _corner_densities(rect1)
    print("rect1 corner_dens [tl,tr,br,bl]:", [round(v, 4) for v in d1])
    print("detect_orientation_k(rect1) =", detect_orientation_k(rect1))

    # rect1 中真值框位置
    fwd1 = apply_points_M(poly, M_p)
    print("fwd in rect1:", fwd1.round(1).tolist())

    # rect2 中真值框位置（直接对 rect1 旋转 k 次）
    k = r.orient_k
    if k == 1:
        rect2 = cv2.rotate(rect1, cv2.ROTATE_90_CLOCKWISE)
    elif k == 2:
        rect2 = cv2.rotate(rect1, cv2.ROTATE_180)
    elif k == 3:
        rect2 = cv2.rotate(rect1, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        rect2 = rect1
    print("rect2:", rect2.shape, "== rectified?", rect2.shape == r.rectified.shape)
    print("rect2 corner_dens:", [round(v, 4) for v in _corner_densities(rect2)])

    # 直接验证 rect2 右下区域有没有标题栏网格（画网格线特征）
    gray = cv2.cvtColor(rect2, cv2.COLOR_BGR2GRAY)
    h2, w2 = rect2.shape[:2]
    for tag, sl in [("BL", gray[int(h2*0.75):, :int(w2*0.4)]),
                    ("BR", gray[int(h2*0.75):, int(w2*0.6):])]:
        print(f"  {tag} block dark={float((sl<100).mean()):.3f}")


if __name__ == "__main__":
    main()
