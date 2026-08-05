# code-box_detector — 工程图纸物料编码自动检测系统

输入带标准外层粗边框的工程扫描图纸（**正面**、任意角度 0~360° 旋转、可 180° 倒置，固定公司模板、标题栏格式统一、物料编码单元格在标题栏右下角），输出原始图纸上物料编码单元格的矩形框坐标与置信度，支持可视化画框。

**核心架构：前置自动转正 + 正向 YOLO 检测 + 坐标逆映射回原图**

```
原始任意角度图纸 → 外框检测与倾斜校正 → 方向判别(0/90/180/270) → 标准正向图
→ 正向 YOLO 推理 → 后处理规则过滤 → 坐标逆映射回原图 → 输出框+置信度 / 画框图
```

## 技术栈
Python 3.13 + OpenCV + YOLOv8（ultralytics）+ PyTorch（CUDA）

## 快速开始

### 1. 安装依赖
```bash
pip install ultralytics opencv-python numpy
```
（如使用 GPU 需安装对应版本 PyTorch；CPU 也可运行，速度略慢）

### 2. 合成数据（可选的训练数据来源）
```bash
python -m src.synthetic --mode forward --num 240 --out data/yolo   # 正向训练图
python -m src.synthetic --mode rotated --num 60 --out data/rotated # 任意角度测试图
```

### 3. 推理（直接使用已训练模型）
```bash
python pipeline.py --image <任意角度图纸路径> --weights weights/matcode_real3_best.pt
# 输出画框图 output/result.jpg + JSON（原图坐标框 + 置信度）
```

### 4. 训练 / 微调
```bash
# 从预训练权重训练（需 weights/yolov8n.pt）
python train_yolo.py --epochs 100 --device 0 --name matcode

# 从已有模型微调（真实样本需先转正，见 scripts/prep_real.py）
python train_yolo.py --weights weights/matcode_real3_best.pt --epochs 60 --device 0 --name my_finetune
```

### 5. 真实数据接入
```bash
# 把真实图纸放入 data/real/images/ 后：
python scripts/prep_real.py          # 原图 → 转正图 + 自动标注（基于固定模板）
python scripts/eval_real.py          # 端到端评估（对 data/real 全部图纸）
```

### 6. 批量检测（桌面双击脚本）
把 `scripts/detect_folder.py` + `scripts/检测.bat` 复制到放图纸的文件夹，双击 `检测.bat`：
- 自动检测该文件夹内所有图片（jpg/png/bmp/webp）
- 标注图输出到上级目录的 `result/` 子文件夹，并生成 `检测报告.txt`（逐张耗时 + 总耗时）

## 目录结构
```
pipeline.py               # 端到端主链路入口
train_yolo.py             # 训练入口
src/
  synthetic/              # 合成图纸生成器（模板 + 任意旋转/透视 + 真值标注）
  orientation/            # 前置转正（外框检测 → 透视校正 → 4 向方向判别）
  yolo_utils/             # YOLO 推理封装
  postprocess.py          # 规则后处理
  inverse.py              # 坐标逆映射（正向图 → 原图）
  visualize.py            # 画框可视化
scripts/                  # 预处理 / 评估 / 调试 / 批量检测脚本
weights/                  # 模型权重（matcode_real3_best.pt / .onnx）
```

## 模型
- `weights/matcode_real3_best.pt`：合成 204 + 真实 16 混合微调（真实 16/16 检出，IoU 均值 0.913；合成 60/60，IoU 0.972）
- `weights/matcode_real3_best.onnx`：导出的 ONNX 版本（输入 1×3×640×640 RGB，输出 1×5×8400，opset 12）

## 说明
- 训练数据坐标系坑：训练图像必须用**转正图**（与推理输入一致），标注基于转正图坐标系。
- OpenCV 5.0：`warpAffine/warpPerspective` 的 `borderValue` 必须传三通道元组 `(255,255,255)`，标量只填 B 通道。
- 真实模板（深圳佳信新科技）：标题栏 4 大行 × 3 大列，物料编码单元格 = 第 3 大行第 3 大列。
