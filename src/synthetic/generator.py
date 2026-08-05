"""正向图纸模板渲染器：模拟带标准粗外框 + 标题栏（含物料编码单元格）的工程扫描图纸。

产出：正向标准图（BGR ndarray）+ 物料编码单元格像素坐标（四边形 4 点）。
所有扰动（缩放/亮度/噪声/线宽/网格几何）由 rng 驱动，用于增强 YOLO 泛化。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise FileNotFoundError("未找到中文字体，请安装 msyh.ttc / simhei.ttf")


@dataclass
class SynthConfig:
    # 纸张（A3 比例 ~1.414）
    w_range: Tuple[int, int] = (1400, 1800)
    h_range: Tuple[int, int] = (1000, 1260)
    # 外粗边框
    margin_range: Tuple[int, int] = (40, 70)
    border_w_range: Tuple[int, int] = (7, 13)
    # 标题栏（右下角）
    title_w_ratio: Tuple[float, float] = (0.34, 0.44)
    title_h_ratio: Tuple[float, float] = (0.17, 0.22)
    title_rows: int = 3
    title_cols: int = 5
    # 物料编码单元格在标题栏网格中的位置（行、列、跨行、跨列）
    mat_cell: Tuple[int, int, int, int] = (0, 2, 1, 1)
    # 中部图形数量
    shape_min: int = 3
    shape_max: int = 8
    # 扰动幅度
    noise_sigma: float = 3.0
    brightness_std: float = 18.0
    scale_range: Tuple[float, float] = (0.85, 1.15)
    line_jitter: float = 1.5  # 线条像素抖动
    fonts: List[str] = field(default_factory=lambda: FONT_CANDIDATES)

    def rng_dims(self, rng: np.random.Generator) -> Tuple[int, int]:
        w = int(rng.integers(*self.w_range))
        h = int(rng.integers(*self.h_range))
        return w, h


# 标题栏单元格标签（固定公司模板语义，渲染时随机打散到其余格子）
CELL_LABELS = ["物料编码", "图号", "图名", "日期", "比例", "设计", "审核", "批准", "版本", "单位"]

# 物料编码值候选格式
MAT_VALUE_TEMPLATES = [
    lambda rng: f"DWG-{rng.integers(2019, 2026)}-{rng.integers(1, 9999):04d}",
    lambda rng: f"MC-{rng.integers(0, 100):02d}-{rng.integers(1, 999):03d}",
    lambda rng: f"JD-{rng.integers(0, 26):02d}-{rng.integers(1, 9999):04d}",
    lambda rng: f"QJ-{rng.integers(1, 99):02d}A{rng.integers(1, 999):03d}",
]


def _pt_jitter(rng: np.random.Generator, pts, amp: float):
    return pts + rng.normal(0.0, amp, size=pts.shape)


def render_template(rng: np.random.Generator, cfg: SynthConfig | None = None) -> dict:
    """渲染一张正向标准图纸。

    Returns:
        dict: img (BGR, uint8), mat_poly (4x2 float, 物料编码单元格四边形),
              mat_xyxy (2x2 float 外接矩形), title_rect, info
    """
    cfg = cfg or SynthConfig()
    w, h = cfg.rng_dims(rng)

    # 字体按纸张尺寸动态缩放
    font_title = _load_font(max(20, int(h * 0.045)))
    font_cell = _load_font(max(13, int(h * 0.028)))
    font_val = _load_font(max(15, int(h * 0.032)))

    img = np.full((h, w, 3), 255, np.uint8)
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)

    def line(p1, p2, width, color=(0, 0, 0)):
        j = _pt_jitter(rng, np.array([p1, p2], float), cfg.line_jitter)
        draw.line([tuple(j[0]), tuple(j[1])], fill=color, width=max(1, int(width)))

    def rect(xyxy, width, color=(0, 0, 0)):
        pts = np.array(xyxy, float).reshape(2, 2)
        j = _pt_jitter(rng, pts, cfg.line_jitter)
        draw.rectangle([tuple(j[0]), tuple(j[1])], outline=color, width=max(1, int(width)))

    margin = int(rng.integers(*cfg.margin_range))
    border_w = int(rng.integers(*cfg.border_w_range))

    # ---- 外粗边框（主框 + 内侧细框） ----
    rect((margin, margin, w - margin, h - margin), border_w)
    inner_gap = int(border_w * 0.6) + 2
    inner = margin + border_w + inner_gap
    rect((inner, inner, w - inner, h - inner), 2)

    # ---- 中部工程图形（细线、深灰，模拟图元） ----
    for _ in range(int(rng.integers(cfg.shape_min, cfg.shape_max + 1))):
        c = (60, 60, 60)
        lw = int(rng.integers(1, 3))
        kind = rng.integers(0, 3)
        x0 = rng.integers(inner + 40, int(w * 0.5))
        y0 = rng.integers(inner + 40, int(h * 0.55))
        if kind == 0:
            x1 = rng.integers(x0 + 120, w - inner - 60)
            y1 = rng.integers(y0 + 80, int(h * 0.75))
            rect((x0, y0, x1, y1), lw, c)
        elif kind == 1:
            cx, cy = rng.integers(x0, w - inner - 100), rng.integers(y0, int(h * 0.7))
            r = int(rng.integers(40, 130))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c, width=lw)
        else:
            x1 = rng.integers(x0 + 150, w - inner - 60)
            y1 = rng.integers(y0, int(h * 0.7))
            line((x0, y0), (x1, y1), lw, c)

    # ---- 图名（顶部居中） ----
    name = rng.choice(["机械加工件图纸", "装配图", "零件图", "结构详图", "焊接件图纸"])
    tb = draw.textbbox((0, 0), name, font=font_title)
    tw = tb[2] - tb[0]
    draw.text(((w - tw) / 2, inner + 30), name, fill=(0, 0, 0), font=font_title)
    # 图名下划线
    line(((w - tw) / 2, inner + 30 + (tb[3] - tb[1]) + 8), ((w + tw) / 2, inner + 30 + (tb[3] - tb[1]) + 8), 2)

    # ---- 左下角公司名 ----
    company = "华东机械设计有限公司"
    cb = draw.textbbox((0, 0), company, font=font_cell)
    draw.text((inner + 20, h - inner - (cb[3] - cb[1]) - 25), company, fill=(0, 0, 0), font=font_cell)

    # ---- 标题栏（右下角网格） ----
    tw_r = rng.uniform(*cfg.title_w_ratio)
    th_r = rng.uniform(*cfg.title_h_ratio)
    tw = int(w * tw_r)
    th = int(h * th_r)
    t_x0 = w - margin - border_w - inner_gap - tw  # 外框内侧
    t_y0 = h - margin - border_w - inner_gap - th
    t_x1, t_y1 = t_x0 + tw, t_y0 + th

    rows, cols = cfg.title_rows, cfg.title_cols
    cw = tw / cols
    chh = th / rows

    # 画网格（竖线 + 横线）
    for i in range(cols + 1):
        x = t_x0 + i * cw
        line((x, t_y0), (x, t_y1), 2)
    for j in range(rows + 1):
        y = t_y0 + j * chh
        line((t_x0, y), (t_x1, y), 2)

    # 标题栏大标签（左下角竖排"标题栏"）
    draw.text((t_x0 + 6, t_y0 + th - 30), "标题栏", fill=(0, 0, 0), font=font_cell)

    # 物料编码单元格几何
    mr, mc, mrs, mcs = cfg.mat_cell
    mx0 = t_x0 + mc * cw
    my0 = t_y0 + mr * chh
    mx1 = t_x0 + (mc + mcs) * cw
    my1 = t_y0 + (mr + mrs) * chh
    mat_poly = np.array([[mx0, my0], [mx1, my0], [mx1, my1], [mx0, my1]], np.float32)

    # 物料编码单元格内容：标签 + 编码值
    mat_val = rng.choice(MAT_VALUE_TEMPLATES)(rng)
    val_font = font_val
    if (t_x1 - mx0) < 100:  # 格子太窄时缩小字体
        val_font = _load_font(max(11, int(h * 0.022)))
    draw.text((mx0 + 6, my0 + 4), "物料编码", fill=(0, 0, 0), font=font_cell)
    vb = draw.textbbox((0, 0), mat_val, font=val_font)
    vx = mx0 + 6
    vy = my1 - (vb[3] - vb[1]) - 8
    if vy < my0 + (my1 - my0) / 2:  # 格子太矮，覆盖标签下方
        vy = my0 + (my1 - my0) * 0.55
    draw.text((vx, vy), mat_val, fill=(0, 0, 0), font=val_font)

    # 其余单元格填充标签
    labels = rng.permutation(CELL_LABELS).tolist()
    li = 0
    for j in range(rows):
        for i in range(cols):
            if j == mr and i in range(mc, mc + mcs):
                continue
            if li >= len(labels):
                break
            lb = labels[li]
            li += 1
            cx0 = t_x0 + i * cw + 4
            cy0 = t_y0 + j * chh + 3
            # 超宽标签缩字
            f = font_cell
            bb = draw.textbbox((0, 0), lb, font=f)
            if (bb[2] - bb[0]) > cw - 8:
                f = _load_font(max(10, int(h * 0.02)))
            draw.text((cx0, cy0), lb, fill=(0, 0, 0), font=f)

    # ---- 噪声 / 亮度 / 缩放 扰动 ----
    img = np.asarray(pil).copy()
    # 亮度/对比度
    b = rng.normal(0, cfg.brightness_std)
    a = rng.uniform(0.92, 1.08)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    # 噪声
    if cfg.noise_sigma > 0:
        noise = rng.normal(0, cfg.noise_sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    scale = rng.uniform(*cfg.scale_range)
    if abs(scale - 1.0) > 1e-3:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        mat_poly *= scale

    return {
        "img": img,
        "mat_poly": mat_poly,
        "mat_xyxy": np.array([mat_poly[:, 0].min(), mat_poly[:, 1].min(),
                              mat_poly[:, 0].max(), mat_poly[:, 1].max()], np.float32),
        "title_rect": np.array([t_x0, t_y0, t_x1, t_y1], np.float32) * scale,
        "mat_value": mat_val,
        "info": {"w": w, "h": h, "angle_deg": 0.0},
    }


if __name__ == "__main__":
    import os

    rng = np.random.default_rng(42)
    r = render_template(rng)
    out = os.path.join("output", "synthetic_sample.jpg")
    os.makedirs("output", exist_ok=True)
    img = r["img"].copy()
    cv2.rectangle(img, tuple(r["mat_xyxy"][:2].astype(int)), tuple(r["mat_xyxy"][2:].astype(int)), (0, 0, 255), 3)
    cv2.imwrite(out, img)
    print("wrote", out, "| mat value:", r["mat_value"], "| poly:", r["mat_poly"].round(1).tolist())
