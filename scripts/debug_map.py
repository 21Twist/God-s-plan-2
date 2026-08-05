"""调试：检查失败样例的真值 poly 与映射一致性。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import _corner_densities, apply_points_M, rectify_image


def main() -> None:
    annos = json.load(open("data/rotated/annotations.json", encoding="utf-8"))
    for a in annos:
        img = cv2.imread(os.path.join("data/rotated", a["image"]))
        r = rectify_image(img)
        H, W = r.rectified.shape[:2]
        poly = np.array(a["mat_poly"], np.float32)
        fwd = apply_points_M(poly, r.M)
        fx1, fy1 = fwd.min(axis=0)
        fx2, fy2 = fwd.max(axis=0)
        in_right = fx1 > W * 0.5 and fy1 > H * 0.4
        if not in_right:
            d = _corner_densities(r.rectified)
            print(f"{a['image']} ang={a['angle_deg']:6.1f} k={r.orient_k} rect={W}x{H}")
            print(f"  gt_poly={poly.round(0).tolist()}")
            print(f"  fwd_poly={fwd.round(0).tolist()} -> xyxy=({fx1:.0f},{fy1:.0f},{fx2:.0f},{fy2:.0f}) norm=({fx1/W:.2f},{fy1/H:.2f})")
            print(f"  corner_dens={[round(v,3) for v in d]}")
            # 反向验证：rectified 右下区域像素黑占比（标题栏应在此）
            br = r.rectified[int(H*0.8):, int(W*0.6):]
            print(f"  rectified br block dark={float((cv2.cvtColor(br, cv2.COLOR_BGR2GRAY)<100).mean()):.3f}")


if __name__ == "__main__":
    main()
