"""端到端主链路：任意角度图纸 → 物料编码框（原图坐标）+ 可视化。

用法:
  python pipeline.py --image <图纸路径> [--weights runs/matcode/weights/best.pt]
                     [--out output/result.jpg] [--save-rectified 1]

执行链路:
  原图 → 前置转正(外框检测+透视校正+方向判别) → 正向 YOLO 推理
  → 后处理规则过滤 → 坐标逆映射回原图 → 输出框+置信度 / 画框图
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2

from src.inverse import map_detections
from src.orientation.rectify import rectify_image
from src.postprocess import filter_detections
from src.visualize import draw_boxes
from src.yolo_utils.inference import MaterialCodeDetector


def run(image_path: str, weights: str, out_path: str,
        save_rectified: bool = False, conf: float = 0.25) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    detector = MaterialCodeDetector(weights, conf=conf)
    t0 = time.perf_counter()

    # 1) 前置转正
    r = rectify_image(img)
    if not r.success:
        print("警告: 外框检测失败，跳过转正（按原图检测）")

    # 2) 正向推理
    raw = detector.predict(r.rectified)

    # 3) 后处理
    H, W = r.rectified.shape[:2]
    dets = filter_detections(raw, H, W, conf_thr=conf)

    # 4) 逆映射回原图
    dets = map_detections(dets, r.inv_M)

    # 5) 输出
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    vis = draw_boxes(img, dets)
    cv2.imwrite(out_path, vis)
    if save_rectified:
        rp = os.path.splitext(out_path)[0] + "_rectified.jpg"
        cv2.imwrite(rp, r.rectified)

    result = {
        "image": image_path,
        "rectify_ok": r.success,
        "orient_k": r.orient_k,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "boxes": [
            {
                "conf": round(d["conf"], 4),
                "xyxy_original": [round(v, 2) for v in d["orig_xyxy"].tolist()],
                "poly_original": [[round(v, 2) for v in p] for p in d["orig_poly"].tolist()],
            }
            for d in dets
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="物料编码框检测主链路")
    ap.add_argument("--image", dest="image_path", required=True, help="输入图纸路径（任意角度）")
    ap.add_argument("--weights", default="weights/matcode_real3_best.pt")
    ap.add_argument("--out", dest="out_path", default="output/result.jpg")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--save-rectified", action="store_true", help="同时保存转正图")
    run(**vars(ap.parse_args()))


if __name__ == "__main__":
    main()
