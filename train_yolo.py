"""训练 YOLOv8 检测物料编码单元格（正向图纸）。

用法:
  python train_yolo.py [--epochs 100] [--imgsz 640] [--batch -1] [--device 0]
                       [--data data/yolo/data.yaml] [--weights weights/yolov8n.pt]

训练数据来自合成器生成的 data/yolo/（正向图 + 物料框标签）。
"""
from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description="训练物料编码单元格检测器")
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1)  # -1 = 自动
    ap.add_argument("--device", default=0)
    ap.add_argument("--name", default="matcode")
    ap.add_argument("--project", default="runs")
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=30,
        workers=2,
    )
    print("训练完成:", f"{args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
