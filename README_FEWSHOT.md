# Few-shot 语义分割

本项目在 **PASCAL-5i** 上实现基于**原型网络**的 few-shot 语义分割：训练与推理流程均可在本仓库内完成。

## 1. 环境与依赖

```bash
pip install -r requirements.txt
```

需要 Python 3.8+，并建议使用带 CUDA 的 PyTorch。

## 2. 数据集下载

将 PASCAL VOC 2012 下载到项目根目录下的 `voc2012`：

```bash
python download_dataset.py
```

脚本会下载并解压 VOC 2012，并在 `voc2012/` 下生成 `JPEGImages`、`SegmentationClass`、`ImageSets`，供 PASCAL-5i 及本仓库脚本使用。

若网络较慢，可自行从 [VOC 官网](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) 或 [镜像](https://pjreddie.com/projects/pascal-voc-dataset-mirror/) 下载 `VOCtrainval_11-May-2012.tar`，放到 `voc2012/` 后再次运行 `download_dataset.py` 完成解压与目录整理。

## 3. 训练

在 **PASCAL-5i** 上按 fold 训练（例如 fold 0：测试类为前 5 类，训练用其余 15 类）：

```bash
python train.py --data_root voc2012 --fold 0 --k_shot 1 --epochs 50 --save_dir checkpoints
```

常用参数：

- `--fold`：测试 fold（0–3），训练时使用除该 fold 对应 5 类外的所有类。
- `--k_shot`：每类 support 样本数（默认 1）。
- `--episodes`：每个 epoch 的 episode 数（默认 500）。
- `--lr`：学习率（默认 1e-4）。
- `--save_every`：每多少 epoch 保存一次权重。

权重会保存在 `checkpoints/fold0_epoch*.pt` 和 `checkpoints/fold0_last.pt`。

## 4. 验证集评估（mIoU）

在指定 fold 的验证集上计算 mIoU：

```bash
python evaluate.py --checkpoint checkpoints/fold0_last.pt --data_root voc2012 --fold 0 --n_episodes 200
```

## 5. 推理

给定若干张 **support 图像 + 对应二值掩码** 和一张 **query 图像**，预测 query 的掩码并保存：

```bash
python inference.py --checkpoint checkpoints/fold0_last.pt \
  --support_img path/to/sup1.jpg path/to/sup2.jpg \
  --support_mask path/to/sup1_mask.png path/to/sup2_mask.png \
  --query_img path/to/query.jpg \
  --output pred_mask.png
```

- `support_img` / `support_mask`：一一对应，可为多张（多 shot）。
- 掩码为二值图（前景 >127 视为 1），格式 PNG 即可。

## 6. 项目结构说明

- `download_dataset.py`：下载并整理 VOC 2012 到 `voc2012/`。
- `data/dataset.py`：PASCAL-5i 的 episode 数据集（support/query 采样）。
- `model/backbone.py`：ResNet50 骨干。
- `model/prototype_net.py`：基于 support 特征原型的 few-shot 分割网络。
- `train.py`：训练入口。
- `evaluate.py`：验证集 mIoU 评估。
- `inference.py`：单次推理（自定义 support/query 图像）。
- `pascal-5/`：原有 PASCAL-5i 数据准备脚本（可选，本仓库训练直接使用 `voc2012`）。

## 7. 方法简述

- **骨干**：ImageNet 预训练 ResNet50，取最后一层特征图。
- **Support**：对 support 特征在 support 掩码内做平均，得到前景原型向量。
- **Query**：query 特征图与原型做通道维点积，得到 logits，再上采样到原图尺寸，二值化得到预测掩码。
- **训练**：每个 episode 随机采样类别与 support/query 图像，对 query 预测做 BCE 损失并反向传播。

按上述步骤即可完成「下载数据集 → 训练 → 评估 → 推理」的完整流程。
