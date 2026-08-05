"""任意角度旋转（0~360，含 180° 倒置）+ 可选透视扰动，输出旋转图与真值标注。

用于端到端测试：前置转正模块把旋转图转正后应能找到物料框，逆映射回原图的框
应与真值四边形（mat_poly）重合。
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .generator import SynthConfig, render_template


def _rotate_img(img: np.ndarray, angle: float, pts: np.ndarray):
    """绕图中心旋转 angle（度，逆时针）。返回旋转图 + 旋转后点（扩展画布坐标）。"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, M, (nw, nh), borderValue=(255, 255, 255), flags=cv2.INTER_LINEAR)
    ones = np.hstack([pts, np.ones((len(pts), 1))])
    new_pts = ones @ M.T
    return out, new_pts


def _perspective_img(img: np.ndarray, pts: np.ndarray, rng: np.random.Generator, max_shift_ratio: float = 0.02):
    """轻微透视扰动（模拟扫描相机角度），保持画布尺寸。"""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    shift = max_shift_ratio * max(w, h)
    dst = src + rng.normal(0, shift / 3, (4, 2)).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, H, (w, h), borderValue=(255, 255, 255), flags=cv2.INTER_LINEAR)
    ones = np.hstack([pts, np.ones((len(pts), 1))])
    new_pts = (H @ ones.T).T
    new_pts = new_pts[:, :2] / new_pts[:, 2:3]
    return out, new_pts


def render_rotated(rng: np.random.Generator, cfg: SynthConfig | None = None,
                   angle_deg: Optional[float] = None, use_perspective: bool = True) -> dict:
    """渲染一张任意角度（可含透视）的图纸。

    Returns:
        dict: img, mat_poly（旋转后物料框四边形，原图像素坐标）,
              mat_xyxy（其外接矩形）, angle_deg（实际施加角度）, info
    """
    cfg = cfg or SynthConfig()
    base = render_template(rng, cfg)
    img = base["img"]
    pts = base["mat_poly"].copy()

    angle = angle_deg if angle_deg is not None else float(rng.uniform(0.0, 360.0))
    img, pts = _rotate_img(img, angle, pts)
    if use_perspective:
        img, pts = _perspective_img(img, pts, rng)

    h, w = img.shape[:2]
    pts = np.clip(pts, 0, [w - 1, h - 1])
    return {
        "img": img,
        "mat_poly": pts.astype(np.float32),
        "mat_xyxy": np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], np.float32),
        "angle_deg": angle,
        "mat_value": base["mat_value"],
        "info": base["info"],
    }
