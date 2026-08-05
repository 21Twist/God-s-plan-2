"""自动定位标题栏网格 v2：形态学提取横竖线，分别投影找峰值。

v1 用原始二值投影，文字笔画干扰大；v2 先用细长核形态学开运算
把"横线/竖线"与"文字笔画"分离，再投影找峰，抗干扰能力强。
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.orientation.rectify import rectify_image


def find_peaks(proj, min_hits, min_gap):
    peaks = []
    i = 0
    n = len(proj)
    while i < n:
        if proj[i] >= min_hits:
            j = i
            while j < n and proj[j] >= min_hits:
                j += 1
            peaks.append(int(round((i + j - 1) / 2)))
            i = j
        else:
            i += 1
    merged = []
    for p in peaks:
        if merged and p - merged[-1] < min_gap:
            merged[-1] = (merged[-1] + p) // 2
        else:
            merged.append(p)
    return peaks if False else merged  # merged


def extract_lines(bw: np.ndarray):
    """形态学提取竖线与横线，返回 (竖线二值图, 横线二值图)。"""
    v = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    h = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    return v, h


def detect_titlebar_grid(img: np.ndarray, region_ratio=(0.55, 0.55), dark_thr=160, verbose=False):
    """在 img 右下角区域检测标题栏网格（转正图坐标系）。

    Returns: dict {x_lines, y_lines, cells, title_rect} 或 None
    """
    h, w = img.shape[:2]
    x0 = int(w * (1 - region_ratio[0]))
    y0 = int(h * (1 - region_ratio[1]))
    roi = img[y0:, x0:]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bw = (gray < dark_thr).astype(np.uint8)

    # 只在 ROI 的右下大部分区域找（排除图纸左下角其他内容）
    rh, rw = roi.shape[:2]
    sub = bw[int(rh * 0.02):, :]

    v_lines_img, h_lines_img = extract_lines(sub)

    # 竖线投影：竖线像素列投影（在竖线图上）
    col_proj = v_lines_img.sum(axis=0)
    row_proj = h_lines_img.sum(axis=1)
    # 自适应阈值：竖线要求至少贯穿 40% 高度
    hh = v_lines_img.shape[0]
    x_lines = find_peaks(col_proj, int(hh * 0.35), 25)
    # 横线要求至少贯穿 25% 宽度
    ww = h_lines_img.shape[1]
    y_lines = find_peaks(row_proj, int(ww * 0.2), 20)

    if len(x_lines) < 2 or len(y_lines) < 2:
        return None

    # 标题栏范围：最左/最右竖线，最上/最下横线（微扩）
    x_lines_g = [x + x0 for x in x_lines]
    y_lines_g = [y + y0 + int(rh * 0.02) for y in y_lines]

    cells = []
    for i in range(len(x_lines_g) - 1):
        for j in range(len(y_lines_g) - 1):
            cells.append([x_lines_g[i], y_lines_g[j], x_lines_g[i + 1], y_lines_g[j + 1]])
    title_rect = [x_lines_g[0], y_lines_g[0], x_lines_g[-1], y_lines_g[-1]]
    if verbose:
        print(f"  sub 区域 {sub.shape[1]}x{sub.shape[0]} | x_lines={len(x_lines_g)} y_lines={len(y_lines_g)}")
    return {"x_lines": x_lines_g, "y_lines": y_lines_g, "cells": cells, "title_rect": title_rect}


def main() -> None:
    out_dir = "output/real_diag/grid_v2"
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for f in sorted(glob.glob("data/real/images/*.jpg")):
        img = cv2.imread(f)
        r = rectify_image(img)
        name = os.path.splitext(os.path.basename(f))[0]
        g = detect_titlebar_grid(r.rectified, verbose=True)
        if g is None:
            print(f"{name}: 网格检测失败")
            continue
        vis = r.rectified.copy()
        for c in g["cells"]:
            cv2.rectangle(vis, tuple(c[:2]), tuple(c[2:]), (0, 0, 255), 2)
        cv2.rectangle(vis, tuple(g["title_rect"][:2]), tuple(g["title_rect"][2:]), (255, 0, 0), 3)
        cv2.imwrite(f"{out_dir}/{name}_grid_v2.jpg", vis)
        summary[name] = {"title_rect": g["title_rect"],
                         "x_lines": g["x_lines"], "y_lines": g["y_lines"],
                         "n_cells": len(g["cells"])}
        print(f"{name}: 标题栏 {g['title_rect']} | 竖线 {len(g['x_lines'])} 横线 {len(g['y_lines'])} "
              f"→ {len(g['cells'])} 格")
    with open(f"{out_dir}/grid_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
