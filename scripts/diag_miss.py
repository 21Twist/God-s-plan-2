"""诊断单张未检出图：转正状态 + 原始 YOLO 响应 + 后处理过滤。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import _corner_scores, rectify_image
from src.postprocess import filter_detections
from src.yolo_utils.inference import MaterialCodeDetector


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/L8053/Desktop/CZUR/input/image_2026_08_03_10_13_76.jpg"
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    print("原图:", img.shape)

    r = rectify_image(img)
    h, w = r.rectified.shape[:2]
    print(f"转正: ok={r.success} k={r.orient_k} 尺寸 {w}x{h}")
    print("标题栏角块分数[tl,tr,br,bl]:", [int(x) for x in _corner_scores(r.rectified)])
    cv2.imwrite("output/diag_76_rectified.jpg", r.rectified)

    det = MaterialCodeDetector("weights/matcode_real3_best.pt", conf=0.02)
    raw = det.predict(r.rectified)
    print(f"原始检测候选({len(raw)}):")
    for d in sorted(raw, key=lambda d: -d["conf"])[:8]:
        x1, y1, x2, y2 = d["xyxy"]
        print(f"  conf={d['conf']:.3f} 框=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
              f"归一化=({x1/w:.2f},{y1/h:.2f},{x2/w:.2f},{y2/h:.2f})")

    kept = filter_detections(raw, *r.rectified.shape[:2])
    print(f"后处理保留: {len(kept)}")
    # 参考：模板物料框位置
    print(f"模板物料框(转正图): x[{0.843*w:.0f},{0.972*w:.0f}] y[{0.883*h:.0f},{0.924*h:.0f}]")


if __name__ == "__main__":
    main()
