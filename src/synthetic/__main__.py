"""CLI：生成合成数据。

用法:
  python -m src.synthetic --mode forward --num 200 --out data/yolo [--seed 0]
  python -m src.synthetic --mode rotated --num 40 --out data/rotated [--seed 0]

forward : 正向标准图 + YOLO 标签（训练/验证集，imgsz=640）
rotated : 任意旋转图 + annotations.json（端到端评估真值）
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .generator import SynthConfig, render_template
from .rotated import render_rotated


def to_yolo_line(xyxy, img_w, img_h, cls=0) -> str:
    x1, y1, x2, y2 = xyxy
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def gen_forward(args) -> None:
    rng = np.random.default_rng(args.seed)
    cfg = SynthConfig()
    img_dir = os.path.join(args.out, "images")
    lab_dir = os.path.join(args.out, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)
    for i in range(args.num):
        r = render_template(rng, cfg)
        img = r["img"]
        h, w = img.shape[:2]
        idx = f"{i:05d}"
        cv2.imwrite(os.path.join(img_dir, f"{idx}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(lab_dir, f"{idx}.txt"), "w") as f:
            f.write(to_yolo_line(r["mat_xyxy"], w, h) + "\n")
    print(f"forward: {args.num} 张写入 {args.out}")


def gen_rotated(args) -> None:
    rng = np.random.default_rng(args.seed)
    cfg = SynthConfig()
    os.makedirs(args.out, exist_ok=True)
    annos = []
    for i in range(args.num):
        r = render_rotated(rng, cfg)
        idx = f"{i:05d}"
        cv2.imwrite(os.path.join(args.out, f"{idx}.jpg"), r["img"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        annos.append({
            "image": f"{idx}.jpg",
            "angle_deg": float(r["angle_deg"]),
            "mat_poly": r["mat_poly"].round(2).tolist(),
            "mat_xyxy": r["mat_xyxy"].round(2).tolist(),
            "mat_value": r["mat_value"],
        })
    with open(os.path.join(args.out, "annotations.json"), "w", encoding="utf-8") as f:
        json.dump(annos, f, ensure_ascii=False, indent=1)
    print(f"rotated: {args.num} 张 + annotations.json 写入 {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="合成图纸数据生成")
    ap.add_argument("--mode", choices=["forward", "rotated"], required=True)
    ap.add_argument("--num", type=int, default=200)
    ap.add_argument("--out", type=str, default="data/yolo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "forward":
        gen_forward(args)
    else:
        gen_rotated(args)


if __name__ == "__main__":
    main()
