"""读取用户标注图上的红框(物料编码格)与蓝框(标题栏)，输出坐标与比例。

用户用画图工具在 *_titlebar_mark.jpg 上画：
  红框 = 物料编码单元格（贴住格子线）
  蓝框 = 整个标题栏外框
本脚本扫描红/蓝像素 → 外接矩形 → 输出绝对坐标 + 归一化比例（相对标注图）。

用法: python scripts/read_mark.py <标注图路径>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np


def _imread_unicode(path: str):
    """支持中文/非 ASCII 路径的图片读取。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def find_color_box(path: str, kind: str):
    """kind: 'red' 或 'blue'。返回 (x1,y1,x2,y2) 外接矩形或 None。"""
    img = _imread_unicode(path)
    h, w = img.shape[:2]
    b = img[:, :, 0].astype(int)
    g = img[:, :, 1].astype(int)
    r = img[:, :, 2].astype(int)
    if kind == "red":
        mask = (r > 120) & (r - g > 60) & (r - b > 60)
    else:  # blue
        mask = (b > 120) & (b - r > 60) & (b - g > 60)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    # 内缩 2px 去掉描边线本身，取内容区域
    x1, y1, x2, y2 = int(xs.min()) + 2, int(ys.min()) + 2, int(xs.max()) - 2, int(ys.max()) - 2
    return (x1, y1, x2, y2), w, h


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "marked.jpg"
    if not os.path.exists(path):
        print(f"文件不存在: {path}")
        sys.exit(1)
    print(f"标注图: {path}")
    for kind, label in (("red", "红框(物料编码格)"), ("blue", "蓝框(标题栏)")):
        res = find_color_box(path, kind)
        if res is None:
            print(f"{label}: 未找到")
            continue
        (x1, y1, x2, y2), w, h = res
        print(f"{label}: 像素=({x1},{y1},{x2},{y2}) 尺寸={x2 - x1}x{y2 - y1}  "
              f"归一化=x[{x1 / w:.4f},{x2 / w:.4f}] y[{y1 / h:.4f},{y2 / h:.4f}]")


if __name__ == "__main__":
    main()
