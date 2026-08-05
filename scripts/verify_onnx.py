"""验证 ONNX 模型可用（onnxruntime 推理一张真实转正图，检查能否检出物料框）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import onnxruntime as ort


def letterbox(img, new=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new, new, 3), color, np.uint8)
    dx, dy = (new - nw) // 2, (new - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = img2
    return canvas, r, dx, dy


def main() -> None:
    from src.orientation.rectify import rectify_image

    sess = ort.InferenceSession("weights/matcode_real3_best.onnx",
                                providers=["CPUExecutionProvider"])
    img = cv2.imread("data/real/images/image_2026_08_03_10_13_59.jpg")
    r = rectify_image(img)
    rect = r.rectified
    lb, scale, dx, dy = letterbox(rect)
    blob = lb[:, :, ::-1].astype(np.float32) / 255.0  # BGR->RGB, 归一化
    blob = np.transpose(blob, (2, 0, 1))[None]
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0]  # (1,5,8400)
    out = out[0]
    cx, cy, w, h, conf = out[0], out[1], out[2], out[3], out[4]
    k = int(np.argmax(conf))
    print(f"最高置信度: {conf[k]:.3f}")
    if conf[k] > 0.25:
        x1 = (cx[k] - w[k] / 2 - dx) / scale
        y1 = (cy[k] - h[k] / 2 - dy) / scale
        x2 = (cx[k] + w[k] / 2 - dx) / scale
        y2 = (cy[k] + h[k] / 2 - dy) / scale
        print(f"检测框(转正图坐标): ({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
        hh, ww = rect.shape[:2]
        print(f"归一化: ({x1 / ww:.3f},{y1 / hh:.3f},{x2 / ww:.3f},{y2 / hh:.3f})  "
              f"期望(0.84,0.88,0.97,0.92)")
        ok = (0.8 < x1 / ww < 0.9) and (0.85 < y1 / hh < 0.92) and (0.9 < x2 / ww < 1.0)
        print("ONNX 验证: 通过" if ok else "ONNX 验证: 位置异常")
    else:
        print("ONNX 验证: 未检出")


if __name__ == "__main__":
    main()
