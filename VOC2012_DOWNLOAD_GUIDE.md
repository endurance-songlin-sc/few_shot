# PASCAL VOC 2012 数据集下载指南

## 下载链接

### 官方源 (推荐)
**网址**: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar

### 镜像源 (如果官方源慢)
1. **PJReddie 镜像**: https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar
2. **Waikato 镜像**: https://datasets.cms.waikato.ac.nz/ufdl/data/pascalvoc2012/VOCtrainval_11-May-2012.tar

### 其他来源
- **Kaggle**: https://www.kaggle.com/datasets/huanghanchina/pascal-voc-2012
- **百度网盘**: 搜索 "VOC2012 数据集"

---

## 文件信息

| 项目 | 信息 |
|------|------|
| 文件名 | VOCtrainval_11-May-2012.tar |
| 文件大小 | 约 1.99 GB (1990 MB) |
| 包含内容 | 训练集 + 验证集 |
| 图像数量 | 2913 张 (train: 1464, val: 1449) |

---

## 放置位置

将下载的文件放到以下目录：

```
E:\python\few_shot实验\voc2012\VOCtrainval_11-May-2012.tar
```

完整路径：`e:\python\few_shot实验\voc2012\VOCtrainval_11-May-2012.tar`

---

## 验证文件完整性

下载完成后，请检查文件大小：
- **正确大小**: 约 1990 MB (1.99 GB)
- **如果小于 1800 MB**: 文件不完整，需要重新下载

---

## 解压和设置步骤

### 方法一: 运行自动脚本 (推荐)

下载完成后，在项目根目录运行：

```bash
python setup_voc_manual.py
```

脚本会自动：
1. 验证压缩包完整性
2. 解压数据集
3. 整理目录结构
4. 验证数据集完整性

### 方法二: 手动解压

1. 使用解压软件 (如 7-Zip、WinRAR) 解压 `VOCtrainval_11-May-2012.tar`
2. 解压后会得到 `VOCdevkit/VOC2012/` 目录
3. 将 `VOC2012` 下的所有文件夹复制到 `voc2012/` 目录：
   - `JPEGImages/` → `voc2012/JPEGImages/`
   - `SegmentationClass/` → `voc2012/SegmentationClass/`
   - `ImageSets/` → `voc2012/ImageSets/`
   - `Annotations/` → `voc2012/Annotations/`

---

## 正确的目录结构

设置完成后，目录结构应该是：

```
voc2012/
├── Annotations/          # XML 标注文件 (2913 个)
├── ImageSets/
│   ├── Main/            # 分类任务数据划分
│   ├── Segmentation/    # 分割任务数据划分
│   └── ...
├── JPEGImages/          # 原始图像 (2913 张 .jpg)
├── SegmentationClass/   # 语义分割掩码 (2913 张 .png)
└── SegmentationObject/  # 实例分割掩码
```

---

## 数据集内容说明

### 图像文件 (JPEGImages/)
- 格式: JPG
- 数量: 2913 张
- 命名: `2007_000001.jpg`, `2007_000002.jpg`, ...

### 分割掩码 (SegmentationClass/)
- 格式: PNG (调色板模式)
- 数量: 2913 张
- 像素值: 0-20 (对应 21 个类别)

### 类别列表 (21 类)
```
0: background      (背景)
1: aeroplane       (飞机)
2: bicycle         (自行车)
3: bird            (鸟)
4: boat            (船)
5: bottle          (瓶子)
6: bus             (公交车)
7: car             (汽车)
8: cat             (猫)
9: chair           (椅子)
10: cow            (牛)
11: diningtable    (餐桌)
12: dog            (狗)
13: horse          (马)
14: motorbike      (摩托车)
15: person         (人)
16: pottedplant    (盆栽)
17: sheep          (羊)
18: sofa           (沙发)
19: train          (火车)
20: tvmonitor      (显示器)
```

---

## 常见问题

### Q1: 下载速度很慢怎么办？
**A**: 
- 尝试使用下载工具 (IDM、迅雷)
- 使用镜像源
- 从 Kaggle 或百度网盘下载

### Q2: 文件下载不完整怎么办？
**A**: 
- 删除不完整的文件
- 使用支持断点续传的下载工具重新下载
- 验证文件大小是否为 1990 MB

### Q3: 解压失败怎么办？
**A**: 
- 确认文件大小正确 (1990 MB)
- 使用 7-Zip 解压
- 如果仍失败，重新下载文件

### Q4: 如何验证数据集是否正确？
**A**: 运行验证脚本：
```bash
python setup_voc_manual.py
```

---

## 下载后操作

1. 将 `VOCtrainval_11-May-2012.tar` 放到 `voc2012/` 目录
2. 运行 `python setup_voc_manual.py`
3. 等待解压和验证完成
4. 开始训练！

---

## 参考链接

- 官方网站: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/
- 数据集论文: The PASCAL Visual Object Classes (VOC) Challenge
