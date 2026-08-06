"""测试：ws_mc 视频流通道行为 + GrabBase64 后如何取图。"""
import base64
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import websocket

from src.czur_client import CZURClient

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()
MC_URL = "ws://127.0.0.1:9999/"


def show_frame(tag, raw):
    try:
        b64 = raw if isinstance(raw, str) else raw.decode()
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        print(f"{tag}: base64 {len(b64)} 字符, 解码 {img.shape if img is not None else '失败'}")
        return img
    except Exception as e:
        print(f"{tag}: 解码失败 {e}")
        return None


def main() -> None:
    c = CZURClient()
    mc = websocket.create_connection(MC_URL, timeout=5.0)
    try:
        c.connect()
        print("initialize:", c.initialize(LICENSE))
        print("open_device:", c.open_device(index=0))
        time.sleep(2.0)

        # 收 2 帧预览（OpenDevice 后视频流应开始推帧）
        print("\n-- 接收视频流帧（非阻塞探测） --")
        mc.settimeout(3.0)
        for i in range(2):
            try:
                raw = mc.recv()
                show_frame(f"预览帧{i + 1}", raw)
            except Exception as e:
                print(f"预览帧{i + 1}: 无数据 ({type(e).__name__})")

        # GrabBase64
        print("\n-- GrabBase64 --")
        resp = c.grab_base64()
        print("grab_base64 响应:", resp)

        # 抓图后立即收 ws_mc，看是否有新帧（抓图结果）
        print("\n-- 抓图后接收帧 --")
        for i in range(3):
            try:
                raw = mc.recv()
                show_frame(f"抓图后帧{i + 1}", raw)
            except Exception as e:
                print(f"抓图后帧{i + 1}: 无数据 ({type(e).__name__})")
    finally:
        try:
            mc.close()
        except Exception:
            pass
        c.close()


if __name__ == "__main__":
    main()
