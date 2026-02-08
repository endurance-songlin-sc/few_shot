# Few-Shot 图像分割项目文档

## 目录

- [项目概述](#项目概述)
  - [什么是 Few-Shot 分割？](#什么是-few-shot-分割)
  - [应用场景](#应用场景)
- [核心原理](#核心原理)
  - [Prototype Network 架构](#prototype-network-架构)
  - [关键概念](#关键概念)
- [项目结构](#项目结构)
- [数据集：PASCAL-5i](#数据集pasal-5i)
  - [数据集介绍](#数据集介绍)
  - [类别分布](#类别分布)
  - [数据格式](#数据格式)
- [训练流程](#训练流程)
  - [训练参数](#训练参数)
  - [训练过程](#训练过程)
  - [训练输出](#训练输出)
- [推理流程](#推理流程)
  - [基本推理](#基本推理)
  - [带可视化的推理](#带可视化的推理)
  - [输出文件](#输出文件)
- [关键代码解析](#关键代码解析)
  - [模型架构](#模型架构)
  - [数据集](#数据集)
  - [Prototype 计算](#prototype-计算)
- [使用示例](#使用示例)
  - [飞机分割](#飞机分割aeroplane)
  - [火车分割](#火车分割train)
  - [5-shot 推理](#5-shot-推理)
- [常见问题与解决方案](#常见问题与解决方案)
- [性能评估](#性能评估)
  - [评估指标](#评估指标)
  - [评估命令](#评估命令)
  - [预期性能](#预期性能)
- [进阶优化](#进阶优化)
  - [数据增强](#数据增强)
  - [模型改进](#模型改进)
  - [训练技巧](#训练技巧)
- [参考文献](#参考文献)
- [联系与支持](#联系与支持)

---

## 项目概述

本项目实现了一个基于 **Prototype Network** 的 Few-Shot 图像分割系统，能够在仅有少量标注样本（1-shot 或 k-shot）的情况下，对新的图像进行语义分割。

### 什么是 Few-Shot 分割？

Few-Shot Learning（少样本学习）是机器学习的一个分支，旨在让模型能够从极少量的样本中学习新概念。在图像分割任务中：

- **传统分割**：需要大量标注数据训练（通常数千张）
- **Few-Shot 分割**：只需 1-5 张标注样本即可分割新类别

### 应用场景

- 医学影像分割（罕见疾病，样本稀少）
- 工业缺陷检测（新产品，缺乏训练数据）
- 自动驾驶（罕见路况）
- 快速原型开发（无需大量标注）

---

## 核心原理

### Prototype Network 架构

本项目采用 **Prototype-based Few-Shot Segmentation** 方法：

```
Support Set (1-5张带标注图像)
    ↓
特征提取 (Backbone: VGG/ResNet)
    ↓
计算类别原型 (Prototype) = 平均 Support 特征
    ↓
Query 图像特征与原型比较
    ↓
生成分割掩码
```

### 关键概念

#### Support Set（支持集）
- 包含少量带标注的样本（k-shot）
- 用于定义目标类别
- 示例：1张飞机的图像 + 1张飞机的分割掩码

#### Query（查询）
- 需要分割的新图像
- 模型根据 Support Set 学习到的知识来分割 Query

#### Prototype（原型）
- 从 Support Set 提取的特征中心
- 代表该类别的典型特征
- 通过余弦相似度或欧氏距离与 Query 特征比较

#### Episode（ episode）
- 一次训练和推理的基本单元
- 包含：Support Set + Query + 标签
- 训练时随机采样大量 episode

---

## 项目结构

```
few_shot实验/
├── data/
│   ├── __init__.py
│   └── dataset.py          # PASCAL-5i 数据集加载器
├── model/
│   ├── __init__.py
│   ├── backbone.py         # VGG16 特征提取网络
│   └── prototype_net.py    # Prototype Few-Shot 分割网络
├── voc2012/                # VOC2012 数据集
│   ├── JPEGImages/         # 原始图像 (17,125张)
│   ├── SegmentationClass/  # 分割掩码 (2,913张)
│   ├── Annotations/        # XML标注
│   └── ImageSets/          # 数据集划分
├── checkpoints/            # 模型保存目录
├── train.py                # 训练脚本
├── inference.py            # 推理脚本
├── evaluate.py             # 评估脚本
└── COMMANDS.md             # 命令参考
```

---

## 数据集：PASCAL-5i

### 数据集介绍

PASCAL-5i 是基于 PASCAL VOC 2012 的 Few-Shot 分割基准数据集：

- **20个类别** 分为 **4个 fold**（每个 fold 5个类别）
- **交叉验证**：训练时用3个 fold，测试用1个 fold
- **数据划分**：
  - 图像：17,125 张
  - 有分割标注：2,913 张

### 类别分布

| Fold | 类别 |
|------|------|
| Fold 0 | aeroplane, bicycle, bird, boat, bottle |
| Fold 1 | bus, car, cat, chair, cow |
| Fold 2 | diningtable, dog, horse, motorbike, person |
| Fold 3 | pottedplant, sheep, sofa, train, tvmonitor |

### 数据格式

- **图像**：`JPEGImages/2007_XXXXXX.jpg`
- **掩码**：`SegmentationClass/2007_XXXXXX.png` (调色板模式)
- **命名规则**：VOC 使用 `2007_XXXXXX` 格式

---

## 训练流程

### 训练参数

```python
# 关键参数
--fold 0              # 选择测试 fold（0-3）
--k_shot 1            # Support 样本数（1-shot 或 5-shot）
--n_query 1           # Query 样本数
--episodes 500        # 每 epoch 的 episode 数
--epochs 50           # 训练轮数
--lr 1e-4             # 学习率
--crop_size 417       # 图像裁剪尺寸
```

### 训练过程

```powershell
# Windows PowerShell
conda activate yolo
python train.py --epochs 50 --episodes 500 --device cuda --save_dir checkpoints --save_every 10
```

训练过程：
1. 加载 PASCAL-5i 数据集（排除测试 fold 的类别）
2. 每个 epoch 采样 500 个 episode
3. 每个 episode：
   - 随机选择 1 个类别
   - 采样 k-shot Support 样本
   - 采样 1 个 Query 样本
   - 计算 Prototype 并预测 Query 掩码
   - 计算 BCE Loss 并反向传播
4. 每 10 个 epoch 保存模型

### 训练输出

```
checkpoints/
├── fold0_last.pt       # 最终模型
├── fold0_epoch10.pt    # 中间模型
├── fold0_epoch20.pt
└── fold0_epoch30.pt
```

---

## 推理流程

### 基本推理

```powershell
# 必须确保 Support 和 Query 是同一类别！
python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000032.jpg --support_mask voc2012/SegmentationClass/2007_000032.png --query_img voc2012/JPEGImages/2007_000033.jpg --output pred_mask.png
```

### 带可视化的推理

```powershell
python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000032.jpg --support_mask voc2012/SegmentationClass/2007_000032.png --query_img voc2012/JPEGImages/2007_000033.jpg --output pred_mask.png --vis result_vis.png
```

### 输出文件

- `pred_mask.png`：预测的二值掩码（0 或 255）
- `result_vis.png`：可视化结果（4个子图）
  - Query：原始查询图像
  - Pred Mask：预测掩码
  - Overlay (Boundary)：红色边界叠加
  - Alpha Blend：半透明叠加

---

## 关键代码解析

### 模型架构 (`model/prototype_net.py`)

```python
class PrototypeFewShotSeg(nn.Module):
    def forward(self, support_imgs, support_masks, query_imgs):
        # 1. 提取 Support 特征
        # 2. 根据掩码计算 Prototype（掩码平均池化）
        # 3. 提取 Query 特征
        # 4. 计算相似度（余弦相似度）
        # 5. 上采样到原图尺寸
        return logits_list
```

### 数据集 (`data/dataset.py`)

```python
class PASCAL5iDataset(Dataset):
    def __getitem__(self, idx):
        # 1. 随机选择类别
        # 2. 采样 Support 和 Query 图像
        # 3. 加载并预处理
        # 4. 转换为 Tensor
        return episode_dict
```

### Prototype 计算

```python
# 核心逻辑
support_features = backbone(support_imgs)  # [B, C, H, W]
support_masks_down = downsample(support_masks)  # [B, 1, H, W]

# 掩码平均池化：只在掩码区域内平均
prototype = (support_features * support_masks_down).sum(dim=[0,2,3]) / support_masks_down.sum()
```

---

## 使用示例

### 飞机分割（aeroplane）

```powershell
# Support: 2007_000032 (飞机)
# Query: 2007_000033 (飞机)
conda activate yolo
python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000032.jpg --support_mask voc2012/SegmentationClass/2007_000032.png --query_img voc2012/JPEGImages/2007_000033.jpg --output pred_mask.png --vis result_vis.png
```

### 火车分割（train）

```powershell
# Support: 2007_000042 (火车)
# Query: 2007_000123 (火车)
python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000042.jpg --support_mask voc2012/SegmentationClass/2007_000042.png --query_img voc2012/JPEGImages/2007_000123.jpg --output pred_mask_train.png --vis result_vis_train.png
```

### 5-shot 推理

```powershell
# 使用 5 张 Support 图像
python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000032.jpg voc2012/JPEGImages/2007_000243.jpg voc2012/JPEGImages/2007_000256.jpg --support_mask voc2012/SegmentationClass/2007_000032.png voc2012/SegmentationClass/2007_000243.png voc2012/SegmentationClass/2007_000256.png --query_img voc2012/JPEGImages/2007_000033.jpg --output pred_mask_5shot.png
```

---

## 常见问题与解决方案

### Q1: 预测掩码全是白色/黑色

**原因**：
- Support 和 Query 不是同一类别
- 模型未训练好
- 掩码加载错误

**解决**：
```python
# 检查类别是否匹配
python check_images.py

# 确保使用相同类别的图像
# Support: aeroplane, Query: aeroplane ✓
# Support: aeroplane, Query: tvmonitor ✗
```

### Q2: 边界不清晰

**原因**：
- 训练 epoch 不够
- 学习率不合适
- 数据预处理问题

**解决**：
```powershell
# 增加训练 epoch
python train.py --epochs 100 --episodes 1000

# 调整学习率
python train.py --lr 5e-5
```

### Q3: Windows 终端命令错误

**原因**：PowerShell 不支持 `&&`

**解决**：
```powershell
# 错误
conda activate yolo && python train.py

# 正确
conda activate yolo; python train.py
```

### Q4: CUDA 内存不足

**解决**：
```powershell
# 减小 batch size
python train.py --batch_episodes 2

# 使用 CPU
python train.py --device cpu
```

---

## 性能评估

### 评估指标

1. **IoU (Intersection over Union)**
   - 交并比，衡量预测和真实的重叠程度
   - IoU = (预测 ∩ 真实) / (预测 ∪ 真实)

2. **mIoU (mean IoU)**
   - 所有类别的平均 IoU

### 评估命令

```powershell
python evaluate.py --checkpoint checkpoints/fold0_last.pt --fold 0 --k_shot 1
```

### 预期性能

| 方法 | 1-shot mIoU | 5-shot mIoU |
|------|-------------|-------------|
| Prototype (本项目) | ~35-40% | ~45-50% |
| PANet | ~42% | ~52% |
| PFENet | ~61% | ~63% |

> 注：性能取决于训练充分程度和数据集划分

---

## 进阶优化

### 数据增强

```python
# 在 dataset.py 中添加
- 随机翻转
- 随机缩放
- 颜色抖动
- 高斯模糊
```

### 模型改进

- 使用 ResNet50/101 替代 VGG16
- 添加 ASPP (Atrous Spatial Pyramid Pooling)
- 使用注意力机制
- 多尺度特征融合

### 训练技巧

- 学习率衰减
- 早停 (Early Stopping)
- 模型集成
-  harder negative mining

---

## 参考文献

1. **Prototypical Networks** (Snell et al., 2017)
   - 提出 Prototype 概念用于 Few-Shot 学习

2. **PANet** (Wang et al., 2019)
   - Few-Shot 分割的经典方法

3. **PFENet** (Tian et al., 2020)
   - 引入先验引导的 Few-Shot 分割

4. **HSNet** (Min et al., 2021)
   - 使用超列特征的 Few-Shot 分割

---

## 联系与支持

如有问题，请检查：
1. [COMMANDS.md](COMMANDS.md) - 命令参考
2. [VOC2012_DOWNLOAD_GUIDE.md](VOC2012_DOWNLOAD_GUIDE.md) - 数据集说明
3. 代码注释 - 详细实现说明

---

**最后更新**：2026-02-08  
**作者**：AI Assistant  
**版本**：v1.0
