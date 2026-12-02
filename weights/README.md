# 模型权重

## best.pt（已随仓库提供）

| 项目 | 说明 |
| :--- | :--- |
| 结构 | YOLOv10n（detect） |
| 类别 | 3 类：Pass / Outer broken / Fixed plate broken |
| 训练数据 | 630 张 train + 90 张 val，1280×1024 工业图像 |
| 训练配置 | 400 epochs（实际早停于 388），batch 8，imgsz 640，lr0 0.001，从头训练 |
| 最优轮次 | epoch 288（按 fitness 选取） |
| 指标 | P 0.990 / R 0.996 / mAP@50 0.995 / mAP@50-95 0.693 |
| 大小 | 约 5.5 MB |

使用方法：

```bash
# 命令行
python predict.py --source samples/b1.jpg --weights weights/best.pt

# 图形界面（默认会自动加载本权重）
python app/main.py
```

## 如果你想自己训练

```bash
python train.py --model yolov10n.yaml --epochs 400 --batch 8
# 训练完成后把 runs/train/weights/best.pt 覆盖到本目录即可
```

## 关于大文件

`best.pt` 只有 5.5 MB，直接提交到 Git 没有问题。
如果你后续训练了更大的模型（如 `yolov10b/l/x`，40 MB 以上），推荐把权重的
`.pt` 文件放到 **GitHub Releases**（`Releases → Draft a new release → 上传附件`），
仓库里只保留下载说明，避免仓库体积膨胀；如需纳入版本管理，请使用
[Git LFS](https://git-lfs.com/)。
