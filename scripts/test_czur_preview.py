"""观察：open_device 后 mc/sc/ir 是否有预览帧，cmd 是否有 DATAREADY。"""
import base64
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import websocket

from src.czur_client import CZURClient, MC_URL, SC_URL, IR_URL

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()


def try_recv(ws, timeout):
    try:
        ws.settimeout(timeout)
        raw = ws.recv()
        return raw
    except Exception as e:
        return f"<{type(e).__name__}>"


def main() -> None:
    import json as _json
    c = CZURClient(timeout=30)
    extra = {}
    headers = {"Origin": "http://127.0.0.1:8090"}
    try:
        c.connect()  # 指令服务器（也带 Origin 试试）
        for tag, u in (("mc", MC_URL), ("sc", SC_URL), ("ir", IR_URL)):
            extra[tag] = websocket.create_connection(u, timeout=30,
                                                     header=headers)
            print(f"已连接 {tag} {u} (带 Origin)")
        print("initialize:", c.initialize(LICENSE))
        print("open_device:", c.open_device(index=0))

        # 观察 10s：cmd 消息 + 各视频流帧
        t0 = time.time()
        cmd_seen = {}
        while time.time() - t0 < 10:
            # cmd 非阻塞收一条
            try:
                c.ws.settimeout(0.3)
                raw = c.ws.recv()
                try:
                    obj = __import__("json").loads(raw)
                    cmd_seen[obj.get("id")] = cmd_seen.get(obj.get("id"), 0) + 1
                except Exception:
                    print("cmd 非JSON:", raw[:80])
            except Exception:
                pass
            # 各视频流收一条
            for tag, ws in extra.items():
                raw = try_recv(ws, 0.3)
                if isinstance(raw, str) and not raw.startswith("<"):
                    try:
                        arr = np.frombuffer(base64.b64decode(raw[:2000]), dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        print(f"{tag} 帧: {len(raw)} 字符, 解码={'OK' if img is not None else 'FAIL'}")
                    except Exception:
                        print(f"{tag} 数据: {raw[:50]}")
        print("cmd 收到的事件 id 统计:", cmd_seen)
    finally:
        for ws in extra.values():
            try:
                ws.close()
            except Exception:
                pass
        c.close()


if __name__ == "__main__":
    main()
