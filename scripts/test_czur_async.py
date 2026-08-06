"""测试：GrabBase64 后继续接收 ws_cmd 后续消息，看 base64 数据是否异步推送。"""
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


def main() -> None:
    c = CZURClient()
    try:
        c.connect()
        print("initialize:", c.initialize(LICENSE))
        print("open_device:", c.open_device(index=0))
        time.sleep(3.0)
        print("grab_base64:", c.grab_base64())

        # 继续收 ws_cmd 上的后续消息
        print("\n-- 后续消息（最多 5 条，每条 5s 超时） --")
        c.ws.settimeout(5.0)
        for i in range(5):
            try:
                raw = c.ws.recv()
                print(f"消息{i + 1}: 类型={type(raw).__name__} 长度={len(raw)}")
                if isinstance(raw, str):
                    if raw.startswith("{"):
                        print("  JSON:", raw[:200])
                    else:
                        # 可能是 base64 数据
                        try:
                            arr = np.frombuffer(base64.b64decode(raw[:200] + "=="), dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            print(f"  base64? 开头={raw[:40]}... 解码={img.shape if img is not None else '失败'}")
                        except Exception:
                            print("  开头:", raw[:100])
            except Exception as e:
                print(f"消息{i + 1}: 无 ({type(e).__name__})")
    finally:
        c.close()


if __name__ == "__main__":
    main()
