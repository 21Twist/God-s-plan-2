"""批量生成端到端可视化预览（供人工查看）。"""
import json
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
    out_dir = "output/preview/e2e"
    os.makedirs(out_dir, exist_ok=True)
    annos = json.load(open("data/rotated/annotations.json", encoding="utf-8"))
    for a in annos[:6]:
        img = cv2.imread(os.path.join("data/rotated", a["image"]))
        r = rectify_image(img)
        raw = det.predict(r.rectified)
        dets = filter_detections(raw, *r.rectified.shape[:2])
        dets = map_detections(dets, r.inv_M)
        vis = draw_boxes(img, dets)
        name = os.path.splitext(a["image"])[0]
        ang = round(float(a["angle_deg"]))
        cv2.imwrite(f"{out_dir}/{name}_angle{ang}_k{r.orient_k}.jpg", vis)
        print(f"wrote {out_dir}/{name}_angle{ang}_k{r.orient_k}.jpg confs=",
              [round(d['conf'], 2) for d in dets])
    print("previews OK")


if __name__ == "__main__":
    main()
