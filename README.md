# YOLOv10 汽车零件（密封圈）表面缺陷检测

![检测效果](docs/demo.jpg)

基于 YOLOv10n 的汽车密封圈表面缺陷检测系统，包含数据集构建、模型训练、指标评测、
PyQt5 桌面客户端（图片、视频、摄像头实时检测）以及推理与导出脚本。模型 2.3 M 参数、
5.5 MB 权重，在自建 900 张工业图像上 mAP@50 达 99.5%。

## 功能

- 检测三类：合格（Pass）、外密封圈破损（Outer broken）、密封圈固定板破损（Fixed plate broken），单图支持多目标。
- 自建数据集：900 张 1280×1024 工业图像，train 630、val 90、test 180，YOLO 格式标注。
- 桌面客户端：PyQt5 实现，图片、视频、摄像头三种模式，置信度与 IoU 可调，结果表格与一键保存。
- 检测任务运行在 QThread 中，界面不卡顿。
- 提供训练、批量推理、ONNX 与 TensorRT 导出脚本，图片读写支持中文路径。

## 数据集

| 类别 ID | 名称 | 中文名 | train 实例数 |
| :---: | :--- | :--- | :---: |
| 0 | Pass | 合格 | 210 |
| 1 | Outer broken | 外密封圈破损 | 475 |
| 2 | Fixed plate broken | 密封圈固定板破损 | 633 |

900 张图像共 1866 个标注框，图像为 1280×1024 工业相机实拍，标注为 YOLO txt
（class_id cx cy w h，坐标归一化）。数据集体积约 3.4 GB，不随仓库分发，
目录结构与获取方式见 [datasets/README.md](datasets/README.md)。

## 模型与评测

在 val（90 张、182 个框）上的结果：

| 模型 | 输入 | Epochs | Batch | P | R | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv10n | 640 | 388 / 400（最优 288） | 8 | 0.990 | 0.996 | 0.995 | 0.693 |

训练曲线、PR 曲线与混淆矩阵放在 [docs](docs) 目录。

![训练曲线](docs/train_results.png)

## 项目结构

```
.
├── app/            PyQt5 客户端，main.py 为主程序，ui_main.py 为界面
├── configs/        parts_defect.yaml，数据集与类别配置
├── datasets/       数据集说明，数据文件不入库
├── docs/           演示图、训练曲线、PR 曲线、混淆矩阵
├── samples/        6 张样例图，可直接用于测试
├── tools/          images_to_video.py、export_onnx.py
├── weights/        best.pt（5.5 MB）与权重说明
├── train.py        训练入口
├── predict.py      推理入口，支持图片、文件夹、视频、摄像头
└── requirements.txt
```

## 快速开始

环境要求 Python 3.11、PyTorch 2.x，GPU 可选。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

如需完全复现训练，可改用 THU-MIG 版 YOLOv10 源码：

```bash
git clone https://github.com/THU-MIG/yolov10.git
pip install -e yolov10
```

启动界面（默认加载 weights/best.pt）：

```bash
python app/main.py
```

命令行推理：

```bash
python predict.py --source samples/b1.jpg    # 单张图片
python predict.py --source samples           # 整个文件夹
python predict.py --source demo_video.mp4    # 视频
python predict.py --source 0                 # 摄像头
```

训练（先把 configs/parts_defect.yaml 中的 path 指向本地数据）：

```bash
python train.py --data configs/parts_defect.yaml --epochs 150 --batch 8 --device 0
```

导出部署：

```bash
python tools/export_onnx.py --weights weights/best.pt
```

## 常见问题

- 报错 images not found：把 configs/parts_defect.yaml 中的 path 改成绝对路径。
- 界面打不开或提示缺少 PyQt5：执行 pip install PyQt5==5.15.9。
- 显存不足：减小 --batch，或改用 --imgsz 512。
- Windows 下数据加载报错：加 --workers 0。
