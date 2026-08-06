"""严格按用户操作顺序 + Demo 默认参数测试。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.czur_client import CZURClient

LICENSE = open("czur_license.txt", encoding="utf-8").read().strip()


def main() -> None:
    out = os.path.abspath("output/czur_capture_3.jpg")
    if os.path.exists(out):
        os.remove(out)
    c = CZURClient(timeout=30)
    try:
        # 1-4. 按顺序连接 4 个服务器
        c.connect_all()
        # 5-6. 粘贴授权码 + 初始化
        print("初始化:", c.initialize(LICENSE))
        # 7. 打开摄像头
        print("打开摄像头:", c.open_device(index=0))
        # 8-10. 保存名称(绝对路径) + 黑白 + 抓取图像文件（demo 默认 dpi=0 quality=75）
        resp = c.grab_image(filename=out, color=3, dpi=0, quality=75,
                            compress=1, attempts=8, wait_s=2.0)
        print("抓取图像文件:", resp)
        for _ in range(20):
            if os.path.exists(out) and os.path.getsize(out) > 0:
                break
            time.sleep(0.5)
        if os.path.exists(out):
            print(f"✅ 图像已保存: {out} ({os.path.getsize(out)} 字节)")
        else:
            print("文件未出现")
    finally:
        c.close()


if __name__ == "__main__":
    main()
