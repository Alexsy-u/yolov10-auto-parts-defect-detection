# -*- coding: utf-8 -*-
"""
训练脚本 —— YOLOv10 汽车零件（密封圈）缺陷检测

用法示例：
    # 从头训练（论文/本仓库指标对应的配置，需要 THU-MIG 版 yolov10 源码中的 yolov10n.yaml）
    python train.py --model yolov10n.yaml --epochs 400 --batch 8

    # 用预训练权重微调（收敛更快，推荐新手）
    python train.py --model yolov10n.pt --epochs 150 --batch 8

    # 指定 GPU 与数据配置
    python train.py --data configs/parts_defect.yaml --device 0

训练结果默认输出到 runs/train*/：
    weights/best.pt   最优权重（按 fitness 选出）
    weights/last.pt   最后一轮权重
    results.csv       每轮指标（P / R / mAP50 / mAP50-95）
    results.png       指标曲线
    confusion_matrix.png、BoxPR_curve.png 等可视化
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv10 零件缺陷检测训练脚本")
    parser.add_argument("--model", default="yolov10n.pt",
                        help="模型权重或结构 yaml；yolov10n.yaml 表示从头训练，yolov10n.pt 表示加载预训练权重")
    parser.add_argument("--data", default="configs/parts_defect.yaml", help="数据集配置文件")
    parser.add_argument("--epochs", type=int, default=400, help="训练轮数")
    parser.add_argument("--batch", type=int, default=8, help="batch size（显存不足时调小）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入分辨率")
    parser.add_argument("--workers", type=int, default=8, help="数据加载进程数（Windows 报错可改 0）")
    parser.add_argument("--device", default="", help="'' 自动选择, 0 表示第一块 GPU, cpu 表示纯 CPU")
    parser.add_argument("--patience", type=int, default=100, help="早停耐心值")
    parser.add_argument("--lr0", type=float, default=0.001, help="初始学习率")
    parser.add_argument("--project", default="runs", help="输出根目录")
    parser.add_argument("--name", default="train", help="本次实验名称")
    parser.add_argument("--resume", action="store_true", help="从中断处继续训练")
    return parser.parse_args()


def main():
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"找不到数据集配置：{data_path}\n请先按 datasets/README.md 准备数据，并修改 configs/parts_defect.yaml 中的 path。")

    print(f"[INFO] 模型：{args.model}")
    print(f"[INFO] 数据：{data_path.resolve()}")
    print(f"[INFO] 轮数：{args.epochs} | batch：{args.batch} | imgsz：{args.imgsz}")

    model = YOLO(args.model)

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        patience=args.patience,
        lr0=args.lr0,
        project=args.project,
        name=args.name,
        resume=args.resume,
        # 与本仓库实验保持一致的其余设置
        pretrained=True,
        deterministic=True,
        amp=True,
    )

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\n[INFO] 训练结束，最优权重：{best}")
    print("[INFO] 可直接用于界面：python app/main.py")


if __name__ == "__main__":
    main()
