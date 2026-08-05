# -*- coding: utf-8 -*-
"""桌面批量检测脚本（双击运行版）。

功能：
  1. 检测「本脚本所在文件夹」内的所有图片（.jpg/.jpeg/.png/.bmp/.webp）
  2. 每张输出：检出框 + 置信度 + 耗时
  3. 最后输出：全部图片总耗时、平均耗时
  4. 标注图保存到本文件夹下的「标注结果」子文件夹
  5. 同时生成「检测报告.txt」

使用：把本文件和「检测.bat」一起放到放图纸的文件夹，双击「检测.bat」。
"""
import glob
import os
import sys
import time

import numpy as np
import cv2

# 项目路径（本检测脚本依赖项目的模型与代码）
PROJECT_DIR = r"C:\Users\L8053\Desktop\code-box_detector"
WEIGHTS = os.path.join(PROJECT_DIR, "weights", "matcode_real3_best.pt")
# 输出目录：默认 = 脚本所在文件夹的上级目录下的 result（如 CZUR\input → CZUR\result）
# 如需自定义，把下面一行改成绝对路径即可，例如: OUT_DIR = r"D:\结果"
_OUT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(_OUT_ROOT, "result")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

sys.path.insert(0, PROJECT_DIR)
from src.orientation.rectify import rectify_image          # noqa: E402
from src.yolo_utils.inference import MaterialCodeDetector  # noqa: E402
from src.postprocess import filter_detections              # noqa: E402
from src.inverse import map_detections                     # noqa: E402
from src.visualize import draw_boxes                       # noqa: E402


def imread_unicode(path: str):
    """支持中文路径的图片读取。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法读取图片")
    return img


def imwrite_unicode(path: str, img) -> bool:
    """支持中文路径的图片保存。"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def _pause() -> None:
    """等待回车（非交互环境自动跳过）。"""
    try:
        input("\n按回车退出...")
    except EOFError:
        pass


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    files = []
    for ext in IMG_EXTS:
        files += glob.glob(os.path.join(script_dir, "*" + ext))
        files += glob.glob(os.path.join(script_dir, "*" + ext.upper()))
    files = sorted(set(files))

    print("=" * 56)
    print("  工程图纸物料编码自动检测")
    print("=" * 56)
    print("图片目录:", script_dir)
    print("结果目录:", out_dir)
    print()

    if not files:
        print("本文件夹中没有找到图片（支持 .jpg .jpeg .png .bmp .webp）")
        _pause()
        return

    # 模型加载（一次性，不计入单张耗时）
    t0 = time.perf_counter()
    det = MaterialCodeDetector(WEIGHTS)
    load_s = time.perf_counter() - t0
    print(f"模型加载完成（{load_s:.2f} s），共 {len(files)} 张图片\n")

    report = []
    total_ms = 0.0
    n_ok = 0
    for i, f in enumerate(files, 1):
        t1 = time.perf_counter()
        name = os.path.basename(f)
        try:
            img = imread_unicode(f)
            r = rectify_image(img)
            raw = det.predict(r.rectified)
            dets = filter_detections(raw, *r.rectified.shape[:2])
            dets = map_detections(dets, r.inv_M)
            vis = draw_boxes(img, dets)
            out_path = os.path.join(out_dir, os.path.splitext(name)[0] + "_标注.jpg")
            imwrite_unicode(out_path, vis)
            confs = ", ".join(f"{d['conf']:.2f}" for d in dets) if dets else "未检出"
            n_ok += 1
        except Exception as e:
            confs = f"出错: {e}"
        dt_ms = (time.perf_counter() - t1) * 1000
        total_ms += dt_ms
        line = f"[{i}/{len(files)}] {name}: {confs} | 耗时 {dt_ms:.0f} ms"
        print(line)
        report.append(line)

    avg = total_ms / len(files)
    print()
    print("=" * 56)
    print(f"汇总: 共 {len(files)} 张 | 成功 {n_ok} 张")
    print(f"全部图片检测总耗时: {total_ms / 1000:.2f} s")
    print(f"平均: {avg:.0f} ms/张（不含模型加载 {load_s:.2f} s）")
    print("标注图已保存至:", out_dir)
    print("=" * 56)

    with open(os.path.join(out_dir, "检测报告.txt"), "w", encoding="utf-8") as fh:
        fh.write("工程图纸物料编码自动检测报告\n")
        fh.write(f"图片目录: {script_dir}\n")
        fh.write(f"模型加载: {load_s:.2f} s\n\n")
        fh.write("\n".join(report) + "\n\n")
        fh.write(f"汇总: 共 {len(files)} 张 | 成功 {n_ok} 张 | "
                 f"总耗时 {total_ms / 1000:.2f} s | 平均 {avg:.0f} ms/张\n")
    _pause()


if __name__ == "__main__":
    main()
