# -*- coding: utf-8 -*-
"""
推理脚本 —— 用训练好的 YOLOv10 权重检测汽车零件（密封圈）缺陷

用法示例：
    python predict.py --source samples/b1.jpg          # 单张图片
    python predict.py --source samples                  # 整个文件夹
    python predict.py --source demo_video.mp4           # 视频文件
    python predict.py --source 0                        # 摄像头（0 为默认摄像头）
    python predict.py --source samples --conf 0.5 --show # 调整阈值并实时显示

结果默认保存在 runs/predict/<时间戳>/ 下：
    * 图片：<原文件名>_pred.jpg
    * 视频/摄像头：result.mp4
    * 同时输出 labels/ 下的 txt（YOLO 格式，便于二次分析）
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv"}


def imread_unicode(path: str):
    """支持中文路径的图片读取"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str, image) -> bool:
    """支持中文路径的图片保存"""
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if ok:
        buf.tofile(str(path))
    return ok


def collect_images(source: Path):
    if source.is_file():
        return [source]
    return sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS)


def run_images(model, images, conf, iou, out_dir: Path, show: bool):
    """逐张推理并保存标注结果"""
    label_dir = out_dir / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        frame = imread_unicode(str(img_path))
        if frame is None:
            print(f"[WARN] 无法读取图片：{img_path}")
            continue

        result = model(frame, conf=conf, iou=iou, verbose=False)[0]
        annotated = result.plot()

        save_path = out_dir / f"{img_path.stem}_pred.jpg"
        imwrite_unicode(str(save_path), annotated)

        # 保存 YOLO 格式结果
        lines = []
        for box in result.boxes:
            cls_id = int(box.cls)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            h, w = frame.shape[:2]
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (label_dir / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        print(f"[OK] {img_path.name} -> {save_path.name}，检出 {len(result.boxes)} 个目标")

        if show:
            cv2.imshow("predict", annotated)
            if cv2.waitKey(0) == 27:  # ESC 退出
                break

    if show:
        cv2.destroyAllWindows()


def run_stream(model, source, conf, iou, out_dir: Path, show: bool, save_video: bool):
    """视频 / 摄像头逐帧推理"""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频源：{source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if save_video:
        writer = cv2.VideoWriter(str(out_dir / "result.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frames, start = 0, time.time()
    print("[INFO] 按 ESC 或 Q 退出")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        result = model(frame, conf=conf, iou=iou, verbose=False)[0]
        annotated = result.plot()

        if writer is not None:
            writer.write(annotated)

        frames += 1
        if frames % 10 == 0:
            print(f"[INFO] 已处理 {frames} 帧，平均 {frames / (time.time() - start):.1f} FPS")

        if show:
            cv2.imshow("predict", annotated)
            if cv2.waitKey(1) in (27, ord("q")):
                break

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"[INFO] 处理完成，共 {frames} 帧，输出目录：{out_dir}")


def main():
    parser = argparse.ArgumentParser(description="YOLOv10 零件缺陷检测推理脚本")
    parser.add_argument("--weights", default="weights/best.pt", help="权重文件路径")
    parser.add_argument("--source", required=True, help="图片 / 文件夹 / 视频路径，或摄像头编号 0")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--show", action="store_true", help="实时显示窗口")
    parser.add_argument("--no-save", action="store_true", help="不保存结果")
    parser.add_argument("--out", default="", help="自定义输出目录")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"找不到权重文件：{weights}\n请先下载 weights/best.pt（见 README）或自行训练。")

    model = YOLO(str(weights))

    out_dir = Path(args.out) if args.out else Path("runs") / "predict" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    src = args.source
    is_camera = src.isdigit()

    if is_camera or Path(src).suffix.lower() in VIDEO_EXTS:
        run_stream(model, int(src) if is_camera else src,
                   args.conf, args.iou, out_dir, args.show, not args.no_save)
        return

    images = collect_images(Path(src))
    if not images:
        raise SystemExit(f"未在 {src} 中找到图片（支持 {', '.join(sorted(IMG_EXTS))}）")

    print(f"[INFO] 共 {len(images)} 张图片，输出目录：{out_dir}")
    run_images(model, images, args.conf, args.iou, out_dir, args.show)


if __name__ == "__main__":
    main()
