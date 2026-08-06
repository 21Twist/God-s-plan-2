"""按用户 Demo 操作流程实测：连4服务器 → 初始化 → 打开摄像头 → GrabImage。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.czur_client import CZURClient

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()


def main() -> None:
    import time
    out = os.path.abspath("output/czur_capture_1.jpg")
    c = CZURClient()
    try:
        c.connect_all()
        print("initialize:", c.initialize(LICENSE))
        print("open_device:", c.open_device(index=0))
        resp = c.grab_image(filename=out, color=3, dpi=300, quality=90)
        print("grab_image:", resp)
        # 文件异步落盘，轮询等待
        for _ in range(20):
            if os.path.exists(out) and os.path.getsize(out) > 0:
                break
            time.sleep(0.5)
        if os.path.exists(out):
            print(f"图像已保存: {out} ({os.path.getsize(out)} 字节)")
        else:
            print("文件未出现")
    finally:
        c.close()


if __name__ == "__main__":
    main()
