"""确认彩色图检测框位置 + 可视化。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.inverse import map_detections
from src.orientation.rectify import rectify_image
from src.postprocess import filter_detections
from src.visualize import draw_boxes
from src.yolo_utils.inference import MaterialCodeDetector


def main() -> None:
    for tag, path in (("彩色", "output/czur_capture_color.jpg"),
                      ("黑白", "output/czur_capture_3.jpg")):
        img = cv2.imread(path)
        if img is None:
            print(tag, "读取失败")
            continue
        r = rectify_image(img)
        h, w = r.rectified.shape[:2]  # h=高, w=宽
        det = MaterialCodeDetector("weights/matcode_real3_best.pt", conf=0.02)
        raw = det.predict(r.rectified)
        dets = filter_detections(raw, h, w)
        dets = map_detections(dets, r.inv_M)
        print(f"{tag}图: 转正 {w}x{h} 后处理保留 {len(dets)}")
        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            print(f"  conf={d['conf']:.3f} 转正图框=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
                  f"归一化=({x1/w:.2f},{y1/h:.2f},{x2/w:.2f},{y2/h:.2f})")
        vis = draw_boxes(img, dets)
        out = f"output/czur_{tag}_result.jpg"
        cv2.imwrite(out, vis)
        print(f"  可视化已保存: {out}")


if __name__ == "__main__":
    main()
