# 数据集说明

本目录用于放置数据集（**默认不入库**，见根目录 `.gitignore`）。
仓库中只保留本说明文件。

## 1. 目录结构

把数据按下面的结构放好（`images` 与 `labels` 一一对应，文件名相同、后缀不同）：

```
datasets/parts_defect/
├── images/
│   ├── train/      # 630 张
│   ├── val/        #  90 张
│   └── test/       # 180 张
└── labels/
    ├── train/      # 每张图一个 .txt
    ├── val/
    └── test/
```

图片为工业相机拍摄的 **1280 × 1024 BMP**（灰度/近红外风格），
标注为 YOLO 格式：`class_id cx cy w h`，坐标均已归一化到 0~1。

## 2. 类别定义

| class_id | 英文名 | 中文名 | train 实例数 |
| :---: | :--- | :--- | :---: |
| 0 | Pass | 合格 | 210 |
| 1 | Outer broken | 外密封圈破损 | 475 |
| 2 | Fixed plate broken | 密封圈固定板破损 | 633 |

> 合计：900 张图片 / 1866 个标注框（train 1318、val 182、test 366）。
> 一个零件上可能同时存在多个缺陷，因此单图可含多个标注框。

## 3. 修改配置

编辑 `configs/parts_defect.yaml` 中的 `path`，指向本数据的根目录：

```yaml
path: D:/datasets/parts_defect
```

如果提示 *Dataset 'xxx' images not found*，把 `path` 换成绝对路径即可。

## 4. 数据来源与使用声明

- 数据由项目作者在实验室工位上采集并人工标注，仅用于学习与研究。
- 数据集不随仓库分发；如需用于复现实验，请通过 Issue 联系作者，或在你的
  本地环境自行采集同规格图像，再按上述结构组织。
- 若你使用自己的数据，请同步修改 `names`，并重新训练（类别数变化后不能
  直接复用 `weights/best.pt`）。

## 5. 标注小技巧

- 破损区域面积小（部分框宽度仅 30~60 px），建议先放大到 1280 宽再标注。
- “合格”样本建议保留一定比例，避免模型把所有图都判成缺陷。
- 训练前可用 `python -c "from ultralytics.data.utils import check_det_dataset as c; c('configs/parts_defect.yaml')"`
  快速校验数据与标签是否匹配。
