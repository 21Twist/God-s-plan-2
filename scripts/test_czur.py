"""测试 CZUR 完整链路：初始化 → 开摄像头 → GrabBase64。

用法: python scripts/test_czur.py "<license>" [--save output/test_czur.jpg]
"""
import argparse
import base64
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2

from src.czur_client import CZURClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("license", help="SDK 授权码")
    ap.add_argument("--save", default="output/test_czur.jpg", help="保存抓取图")
    args = ap.parse_args()

    c = CZURClient()
    try:
        c.connect()
        print("initialize:", c.initialize(args.license))
        print("open_device:", c.open_device(index=0))
        print("等待视频帧就绪:", c.wait_dataready() is not None)
        resp = c.grab_base64()
        print("grab_base64 响应键:", list(resp.keys()))
        for k, v in resp.items():
            if isinstance(v, str) and len(v) > 100:
                print(f"  {k}: <字符串 {len(v)} 字符>")
            else:
                print(f"  {k}: {v}")
        # 尝试解析 base64 保存
        b64 = resp.get("base64")
        if b64:
            raw = base64.b64decode(b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            print(f"  解码图像: {img.shape if img is not None else '失败'}")
            if img is not None:
                os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
                cv2.imwrite(args.save, img)
                print(f"  已保存: {args.save}")
    finally:
        c.close()


if __name__ == "__main__":
    main()
