# -*- coding: utf-8 -*-
"""拍照 + 检测 一张图纸（双击运行版）。

流程（按用户 Demo 成功顺序）：
  连接4个服务器 → 初始化 → 打开摄像头 → 拍照(灰度黑白, 文件名自动递增)
  → 检测物料编码框 → 标注图输出到 result + 打印各阶段耗时

注：色彩模式用「黑白」(color=3)，按用户确认可用。

用法：把本文件与「拍照检测.bat」放在 CZUR/input，双击 bat。
"""
import base64
import glob
import json
import os
import re
import sys
import time

import numpy as np
import cv2

# ---------- 配置 ----------
PROJECT_DIR = r"C:\Users\L8053\Desktop\code-box_detector"
LICENSE_FILE = os.path.join(PROJECT_DIR, "czur_license.txt")
WEIGHTS = os.path.join(PROJECT_DIR, "weights", "matcode_real3_best.pt")
RESULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "result")

sys.path.insert(0, PROJECT_DIR)
from src.czur_client import CZURClient                       # noqa: E402
from src.orientation.rectify import rectify_image            # noqa: E402
from src.yolo_utils.inference import MaterialCodeDetector    # noqa: E402
from src.postprocess import filter_detections                # noqa: E402
from src.inverse import map_detections                       # noqa: E402
from src.visualize import draw_boxes                         # noqa: E402


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(path)
    return ok


def next_filename(input_dir: str) -> str:
    """找 input 目录里最大的纯数字编号（如 1.jpg），返回下一个（不重复）。"""
    nums = []
    for f in glob.glob(os.path.join(input_dir, "*.jpg")):
        m = re.fullmatch(r"(\d+)\.jpg", os.path.basename(f))
        if m:
            nums.append(int(m.group(1)))
    n = (max(nums) + 1) if nums else 1
    return os.path.join(input_dir, f"{n}.jpg")


def _pause():
    try:
        input("\n按回车退出...")
    except EOFError:
        pass


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = next_filename(script_dir)
    os.makedirs(RESULT_DIR, exist_ok=True)
    license_key = open(LICENSE_FILE, encoding="utf-8").read().strip()

    print("=" * 56)
    print("  拍照 + 物料编码检测（CZUR 扫描仪）")
    print("=" * 56)

    # ---------- 拍照 ----------
    t_photo0 = time.perf_counter()
    c = CZURClient(timeout=30)
    try:
        c.connect_all()
        r_init = c.initialize(license_key)
        if r_init.get("error") != 0:
            print(f"初始化失败 error={r_init.get('error')}（检查 czur_license.txt 与插件服务）")
            _pause()
            return
        r_open = c.open_device(index=0)
        if r_open.get("error") != 0:
            print(f"打开摄像头失败 error={r_open.get('error')}（可能被 Demo/CZURScanner 占用）")
            _pause()
            return
        r_grab = c.grab_image(filename=out_path, color=3, dpi=0, quality=75,
                              compress=1, attempts=8, wait_s=2.0)
        if r_grab.get("error") != 0:
            print(f"拍照失败 error={r_grab.get('error')}")
            _pause()
            return
        # 等待文件落盘
        for _ in range(20):
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                break
            time.sleep(0.5)
    finally:
        c.close()
    t_photo = time.perf_counter() - t_photo0

    if not os.path.exists(out_path):
        print("拍照未生成文件")
        _pause()
        return
    print(f"拍照完成: {out_path} ({os.path.getsize(out_path) // 1024} KB) | 耗时 {t_photo:.2f} s")

    # ---------- 检测 ----------
    t_det0 = time.perf_counter()
    img = imread_unicode(out_path)
    r = rectify_image(img)
    det = MaterialCodeDetector(WEIGHTS)
    raw = det.predict(r.rectified)
    dets = filter_detections(raw, *r.rectified.shape[:2])
    dets = map_detections(dets, r.inv_M)
    vis = draw_boxes(img, dets)
    res_name = os.path.splitext(os.path.basename(out_path))[0] + "_标注.jpg"
    res_path = os.path.join(RESULT_DIR, res_name)
    imwrite_unicode(res_path, vis)
    t_det = time.perf_counter() - t_det0

    print(f"检测完成: 检出 {len(dets)} 个框 | 耗时 {t_det:.2f} s")
    for d in dets:
        print(f"  物料编码框 conf={d['conf']:.3f} 原图坐标="
              f"{[round(v, 1) for v in d['orig_xyxy'].tolist()]}")
    print(f"标注图已保存: {res_path}")
    print("-" * 56)
    print(f"总耗时: {t_photo + t_det:.2f} s（拍照 {t_photo:.2f} s + 检测 {t_det:.2f} s）")
    print("=" * 56)

    with open(os.path.join(RESULT_DIR, "检测报告.txt"), "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {os.path.basename(out_path)} | "
                 f"检出 {len(dets)} | conf={[round(d['conf'], 3) for d in dets]} | "
                 f"拍照 {t_photo:.2f}s 检测 {t_det:.2f}s 总 {t_photo + t_det:.2f}s\n")
    _pause()


if __name__ == "__main__":
    main()
