# YOLO 手势识别阶段检验项目

本项目用于完成“目标检测产品需求矩阵”的阶段检验，实现了：
- 多数据源输入（本地图片/文件夹、本地摄像头、数据库图片）
- YOLO 目标检测与结果展示（位置、置信度、类别、数量、耗时）
- 检测结果保存、历史查询
- MQTT/HTTP 连接测试入口
- YOLO 训练/评估/导出脚本

## 1. 环境准备
```powershell
cd e:\123\YOLO_xm
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. 模型准备
将训练好的权重放到例如 `models/best.pt`，或在页面中填写你的权重路径。

## 3. 启动页面
```powershell
streamlit run app.py
```

## 4. 训练/验证/导出
```powershell
python scripts/train_yolo.py --model yolov8n.pt --data configs/gesture_dataset.yaml
python scripts/evaluate_yolo.py --weights outputs/train/gesture_yolo/weights/best.pt --data configs/gesture_dataset.yaml
python scripts/export_yolo.py --weights outputs/train/gesture_yolo/weights/best.pt --format onnx
```

## 4.1 仅有图片时的自动标注（MediaPipe）
如果原始数据只有图片、没有 `txt` 标注，可先运行自动标注脚本：
```powershell
python scripts/prepare_dataset_mediapipe.py --raw_dir data/raw/images --out_dir data/gesture_dataset --model models/hand_landmarker.task
```
说明：
- 类别来自文件名，默认格式：`类别名 (数字).png`（例如 `ok (12).png`）。
- MediaPipe 只负责生成手部检测框，类别不会再由启发式规则猜测。
- 会自动按类别分层切分 `train/val/test`，并同步更新 `configs/gesture_dataset.yaml` 的 `names`。

## 5. 数据库
- SQLite 文件默认：`data/gesture_yolo.db`
- 检测结果保存后，可在页面“历史查询”中查看。

## 6. 需求追踪与分析文档
- 项目书分析：`docs/毕设项目书分析与改进建议.md`
- 需求矩阵追踪：`docs/需求矩阵实现追踪.md`

## 7. 运行环境建议
- 开发：Windows 10/11 + Python 3.10/3.11
- 部署：Linux (CentOS 7+ 或 Ubuntu 20.04+) + Python 3.10+
- 若部署到服务器，建议为推理服务增加 HTTP API、日志监控和进程守护。
