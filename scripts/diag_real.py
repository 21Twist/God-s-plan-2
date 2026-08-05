"""真实图纸诊断：跑管线 + 输出转正图与检测可视化。"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from src.inverse import map_detections
from src.orientation.rectify import rectify_image
from src.postprocess import filter_detections
from src.visualize import draw_boxes
from src.yolo_utils.inference import MaterialCodeDetector


def main() -> None:
    det = MaterialCodeDetector("weights/matcode_best.pt")
    out_dir = "output/real_diag"
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob("data/real/images/*.jpg"))
    for f in files:
        img = cv2.imread(f)
        h, w = img.shape[:2]
        r = rectify_image(img)
        raw = det.predict(r.rectified)
        dets = filter_detections(raw, *r.rectified.shape[:2])
        dets = map_detections(dets, r.inv_M)
        name = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(f"{out_dir}/{name}_rectified.jpg", r.rectified)
        vis = draw_boxes(img, dets)
        cv2.imwrite(f"{out_dir}/{name}_detect.jpg", vis)
        info = (f"{os.path.basename(f)}: 原图 {w}x{h} | 转正 {r.rectified.shape[1]}x{r.rectified.shape[0]} "
                f"| rectify_ok={r.success} k={r.orient_k} | 检测 {len(dets)} 个: "
                f"{[round(d['conf'], 2) for d in dets]}")
        print(info)


if __name__ == "__main__":
    main()
