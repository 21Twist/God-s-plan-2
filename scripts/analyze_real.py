"""真实图结构分析：标题栏位置验证 + 右下角 ROI 导出（供人工核对物料框位置）。"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from src.orientation.rectify import _corner_scores, rectify_image


def main() -> None:
    out_dir = "output/real_diag/roi"
    os.makedirs(out_dir, exist_ok=True)
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        img = cv2.imread(f)
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]
        s = _corner_scores(r.rectified)
        name = os.path.splitext(os.path.basename(f))[0]
        # 右下角 ROI（标题栏区域，取右下 50% 宽 x 45% 高）
        roi = r.rectified[int(h * 0.55):, int(w * 0.5):]
        cv2.imwrite(f"{out_dir}/{name}_br_roi.jpg", roi)
        # 全图缩略
        thumb = cv2.resize(r.rectified, (800, int(800 * h / w)))
        cv2.imwrite(f"{out_dir}/{name}_rect_thumb.jpg", thumb)
        print(f"{name}: k={r.orient_k} 角块分数[tl,tr,br,bl]={[int(x) for x in s]} 标题栏在右下={'br最大' if s[2] >= max(s) - 1e-6 else '否'}")


if __name__ == "__main__":
    main()
