"""多轮耐心重试：直到 GrabImage 成功且文件落盘。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.czur_client import CZURClient

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()


def main() -> None:
    out = os.path.abspath("output/czur_capture_2.jpg")
    if os.path.exists(out):
        os.remove(out)
    c = CZURClient(timeout=30)
    try:
        c.connect_all()
        print("initialize:", c.initialize(LICENSE))
        # 多轮 open_device 直到成功
        for i in range(5):
            r = c.open_device(index=0)
            print(f"open_device[{i}]:", r)
            if r.get("error") == 0:
                break
            time.sleep(2.0)
        # 多轮抓图直到文件落盘
        for i in range(12):
            print(f"\n-- 抓图轮 {i} --")
            time.sleep(2.0)
            resp = c.grab_image(filename=out, color=3, dpi=300, quality=90,
                                attempts=3, wait_s=1.5)
            print("grab_image:", resp)
            if os.path.exists(out) and os.path.getsize(out) > 1000:
                print(f"✅ 图像已保存: {out} ({os.path.getsize(out)} 字节)")
                break
    finally:
        c.close()


if __name__ == "__main__":
    main()
