"""真实图训练预处理：原图 → 转正图 + 转正图坐标系标注。

训练图像必须与推理输入一致（转正图），标注基于转正图坐标系。
输出: data/real_prep/{images,labels}/<图名>.{jpg,txt}
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from src.orientation.rectify import rectify_image

# 与 gen_labels.py 相同的模板换算常量
ROI_X0, ROI_Y0, ROI_WR, ROI_HR = 0.45, 0.48, 0.55, 0.52
MARK_RED = dict(x1=0.7147, y1=0.7742, x2=0.9487, y2=0.8538)


def red_box_in_rectified(w: int, h: int):
    x1 = (ROI_X0 + MARK_RED["x1"] * ROI_WR) * w
    x2 = (ROI_X0 + MARK_RED["x2"] * ROI_WR) * w
    y1 = (ROI_Y0 + MARK_RED["y1"] * ROI_HR) * h
    y2 = (ROI_Y0 + MARK_RED["y2"] * ROI_HR) * h
    return x1, y1, x2, y2


def main() -> None:
    img_dir = "data/real_prep/images"
    lab_dir = "data/real_prep/labels"
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        img = cv2.imread(f)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        name = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(f"{img_dir}/{name}.jpg", r.rectified, [cv2.IMWRITE_JPEG_QUALITY, 95])
        x1, y1, x2, y2 = red_box_in_rectified(w, h)
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        with open(f"{lab_dir}/{name}.txt", "w") as fh:
            fh.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        print(f"{name}: 转正 {w}x{h} 标注框 ({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
    print("prepared ->", img_dir)


if __name__ == "__main__":
    main()
