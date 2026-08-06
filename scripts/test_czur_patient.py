"""耐心测试：多次 open/grab 尝试 + GrabImage 文件保存备选。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.czur_client import CZURClient

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()


def main() -> None:
    c = CZURClient(timeout=30)
    try:
        c.connect()
        print("initialize:", c.initialize(LICENSE))
        print("open_device:", c.open_device(index=0))

        # 耐心等待 + 多次抓图
        for attempt in range(8):
            time.sleep(3.0)
            resp = c.grab_base64()
            err = resp.get("error")
            print(f"尝试{attempt + 1}: error={err} keys={list(resp.keys())}")
            if err == 0:
                print("GrabBase64 成功！")
                break
    finally:
        c.close()


if __name__ == "__main__":
    main()
