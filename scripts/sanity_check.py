"""合成数据生成器回归校验（供 CI / 人工复跑）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.synthetic.generator import render_template
from src.synthetic.rotated import render_rotated


def main() -> int:
    rng = np.random.default_rng(7)
    for i in range(3):
        r = render_template(rng)
        img = r["img"]
        h, w = img.shape[:2]
        x1, y1, x2, y2 = r["mat_xyxy"]
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h, "out of bounds"
        assert x1 > w * 0.3 and y1 > h * 0.3, "should be bottom-right area"
        dark_rows = np.where((img < 100).any(axis=1))[0]
        top = int(dark_rows[0])
        assert 20 < top < 80, "border should start inside margin"
        print(f"fwd{i}: img={w}x{h} top_border_y={top} mat_xyxy=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")

    r = render_rotated(rng, angle_deg=180.0, use_perspective=False)
    assert (r["mat_poly"] >= 0).all() and (r["mat_poly"] < [r["img"].shape[1], r["img"].shape[0]]).all()
    print("rot180: ok", r["mat_poly"].round(0).tolist())

    r2 = render_rotated(rng, angle_deg=37.0)
    assert (r2["mat_poly"] >= 0).all() and (r2["mat_poly"] < [r2["img"].shape[1], r2["img"].shape[0]]).all()
    print("rot37+persp: ok", r2["mat_poly"].round(0).tolist())

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
