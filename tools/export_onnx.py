# -*- coding: utf-8 -*-
"""
模型导出脚本 —— 把训练好的 .pt 导出为 ONNX / TensorRT 等部署格式

用法示例：
    python tools/export_onnx.py                          # 默认导出 FP32 ONNX
    python tools/export_onnx.py --half                   # FP16（需 GPU）
    python tools/export_onnx.py --format engine --half    # TensorRT（需本机装好 TensorRT）
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLOv10 模型导出")
    parser.add_argument("--weights", default="weights/best.pt")
    parser.add_argument("--format", default="onnx", choices=["onnx", "engine", "openvino", "torchscript"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--half", action="store_true", help="FP16 量化（需要 CUDA 设备）")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"找不到权重文件：{weights}")

    model = YOLO(str(weights))
    out = model.export(format=args.format, imgsz=args.imgsz,
                       opset=args.opset, half=args.half, simplify=True)
    print(f"[OK] 导出完成：{out}")


if __name__ == "__main__":
    main()
