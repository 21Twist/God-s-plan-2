# code-box_detector — 工程图纸物料编码自动检测系统

从零实现：输入带标准外层粗边框的工程扫描图纸（**正面**、任意角度 0~360° 旋转、可 180° 倒置，固定公司模板、标题栏格式统一、物料编码单元格在标题栏右下角），输出原始图纸上物料编码单元格的矩形框坐标与置信度，支持可视化画框。

**核心架构：前置自动转正 + 正向 YOLO 检测 + 坐标逆映射回原图**（已验证：合成数据端到端 60/60 检出，IoU 均值 0.969，71.9ms/张）

```
原始任意角度图纸 → 外框检测与倾斜校正 → 方向判别(0/90/180/270) → 标准正向图
→ 正向 YOLO 推理 → 后处理规则过滤 → 坐标逆映射回原图 → 输出框+置信度 / 画框图
```

## Project
- 技术栈：Python 3.13 + OpenCV + YOLOv8（ultralytics 8.4.107），GPU: RTX 4060（torch 2.6.0+cu124）。PaddleOCR 可选（未启用）。
- 现状：合成数据基线已完成（train 204 / val 36），**待真实样本微调**（放 `data/real/` 后接入）。
- 入口：`pipeline.py`（端到端）；训练入口 `train_yolo.py`；合成数据 `python -m src.synthetic`。

## Commands
- 合成数据生成：`python -m src.synthetic --mode forward --num 240 --out data/yolo` / `--mode rotated --num 60 --out data/rotated`
- 前置转正自测：`python -m src.orientation --data data/rotated --out output/rectify`
- 训练：`python train_yolo.py --epochs 100 --device 0 --name matcode`（纯合成基线）或 `--weights weights/matcode_best.pt --name matcode_real2`（混合微调，输出 `runs/detect/runs/<name>/weights/best.pt`）
- 真实数据预处理（原图→转正图+标注，训练前必做）：`python scripts/prep_real.py`
- 端到端推理：`python pipeline.py --image <图> [--weights weights/matcode_real3_best.pt] [--out output/result.jpg] [--save-rectified]`
- 端到端评估：`python scripts/eval_e2e.py`（合成 60 张）/ `python scripts/eval_real.py`（真实 6 张）
- CZUR 拍照+检测（双击）：`detect_scan_one.py` + `拍照检测.bat`（部署在 `C:\Users\L8053\Desktop\CZUR\input\`），流程：连4服务器→初始化→开摄像头→彩色拍照→递增命名→检测→输出 `CZUR\result\`
- 合成器回归：`python scripts/sanity_check.py`

## Architecture
- `src/synthetic/` — 合成图纸生成器：固定模板（粗外框 + 标题栏网格 + 物料编码单元格 + 中文文字 + 扰动），任意旋转 0~360° + 可选透视，输出原图 + 真值标注。
- `src/orientation/rectify.py` — 前置转正：外框检测（minAreaRect + 极角环 + 长边对齐避免镜像）→ 透视校正 → 方向判别（角块网格结构分数，k=0/1/2/3 顺时针 90° 次数）→ 完整变换矩阵 M 与逆矩阵 inv_M。
- `src/yolo_utils/inference.py` — YOLO 推理封装（正向图 → xyxy + conf）。
- `src/postprocess.py` — 规则过滤：置信度、尺寸占比、宽高比、右下区域约束。
- `src/inverse.py` — 坐标逆映射：正向框 4 角 → inv_M → 原图四边形 + 外接矩形。
- `src/visualize.py` — 原图画框 + 置信度。
- `pipeline.py` — 主链路编排，输出 JSON。
- `scripts/` — sanity_check / eval_e2e / debug_*（调试）。

## Conventions
- 图像坐标用 float (x1, y1, x2, y2) 像素；逆映射回原图前保持浮点精度。
- 中间结果写 `output/`。
- YOLO 标签统一格式 `data/yolo/images/{train,val}` + `labels/`，类别 0 = material_code。
- 训练固定 imgsz=640，从 `weights/yolov8n.pt`（用户本机 ModelTrainer 权重）起步。

## Notes
- **OpenCV 5.0 坑**：`warpAffine/warpPerspective` 的 `borderValue` 必须是 `(255,255,255)` 三通道元组，传标量 `255` 只填 B 通道 → 产生蓝色边框。
- **训练数据坐标系坑（已踩）**：训练图像必须是**转正图**（与推理输入一致），标注基于转正图坐标系；直接用原图训练会 loss 不降、真实图检不出。
- **真实模板**（深圳市佳信新科技）：标题栏 4 大行 × 3 大列，第 1 行 logo+公司名，物料编码单元格 = 第 3 大行第 3 大列（转正图归一化 x 0.843~0.972、y 0.883~0.924）。物料框宽高比 ~4.3（postprocess ar_range 已放宽至 8.0）。
- 真实标注来源：用户在标题栏图上画红框（物料格）+ 蓝框（标题栏），脚本 `scripts/read_mark.py` 读取。
- 待接入：PaddleOCR 方向校验（可选）；更多真实样本 → `data/real/images/` + `python scripts/prep_real.py` → 重训。
