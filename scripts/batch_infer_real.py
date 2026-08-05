"""批量生成真实图检测效果图（原图画框 + 置信度）。

用法: python scripts/batch_infer_real.py [--weights weights/matcode_real3_best.pt]
输出: output/real_result/<图名>.jpg
"""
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
    weights = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else "weights/matcode_real3_best.pt"
    det = MaterialCodeDetector(weights)
    out_dir = "output/real_result"
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob("data/real/images/*.jpg"))
    for f in files:
        img = cv2.imread(f)
        r = rectify_image(img)
        raw = det.predict(r.rectified)
        dets = filter_detections(raw, *r.rectified.shape[:2])
        dets = map_detections(dets, r.inv_M)
        vis = draw_boxes(img, dets)
        name = os.path.splitext(os.path.basename(f))[0]
        out = os.path.join(out_dir, f"{name}.jpg")
        cv2.imwrite(out, vis)
        confs = [round(d["conf"], 2) for d in dets]
        print(f"{name}: 检出 {len(dets)} 个 conf={confs} k={r.orient_k} -> {out}")
    print(f"\n全部输出到 {os.path.abspath(out_dir)}/")


if __name__ == "__main__":
    main()
