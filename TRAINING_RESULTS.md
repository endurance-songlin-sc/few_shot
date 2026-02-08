# 训练结果记录

## 最新训练信息

### 训练配置
| 参数 | 值 |
|------|-----|
| **训练脚本** | `train.py` |
| **数据集** | PASCAL-5i (Fold 0) |
| **训练类别** | aeroplane, bicycle, bird, boat, bottle |
| **测试类别** | bus, car, cat, chair, cow |
| **k-shot** | 1 |
| **Episodes/Epoch** | 500 |
| **验证 Episodes** | 100 |
| **学习率** | 1e-4 |
| **优化器** | Adam |
| **批次大小** | 4 episodes |

### 新增功能

#### 1. 自动清理 Checkpoints
- 训练开始前自动清空 `checkpoints/` 目录
- 避免旧模型干扰
- 可通过 `--clear_checkpoints` 控制

#### 2. 验证指标保存最优模型
- 每轮训练后进行验证（100 episodes）
- 计算验证损失和 IoU
- **仅当验证 IoU 达到最优时保存模型**
- 保存文件：`fold{X}_best.pt`

#### 3. 自动推理
- 训练完成后自动运行推理
- 使用最优模型进行推理
- 生成预测掩码和可视化结果

### 输出文件结构

```
checkpoints/
├── fold0_best.pt              # 最优模型（基于验证 IoU）
├── fold0_last.pt              # 最终模型
├── fold0_epoch{10,20,...}.pt  # 中间模型（可选）
└── training_log_fold0.txt     # 训练日志
```

### 训练日志格式

```
Training Log - Fold 0
============================================================
Total epochs: 50
Best epoch: 35
Best IoU: 0.4234
Total time: 45.2 minutes

Epoch History:
Epoch   Train Loss  Val Loss    Val IoU
1       0.8234      0.7654      0.1234
2       0.7456      0.7123      0.1567
...
```

---

## 推理结果

### 推理配置
| 参数 | 值 |
|------|-----|
| **Support 图像** | `voc2012/JPEGImages/2007_000032.jpg` |
| **Support 掩码** | `voc2012/SegmentationClass/2007_000032.png` |
| **Query 图像** | `voc2012/JPEGImages/2007_000033.jpg` |
| **输出掩码** | `pred_mask.png` |
| **可视化** | `result_vis.png` |

### 输出文件

| 文件 | 描述 |
|------|------|
| `pred_mask.png` | 预测的二值分割掩码 |
| `result_vis.png` | 4合1可视化结果（Query、Pred Mask、Overlay、Alpha Blend）|

---

## 使用方法

### 快速训练（推荐）

```powershell
conda activate yolo
python train.py --epochs 30 --episodes 500 --device cuda
```

### 完整训练

```powershell
conda activate yolo
python train.py --epochs 50 --episodes 1000 --val_episodes 200 --device cuda --save_every 10
```

### 自定义推理图像

```powershell
conda activate yolo
python train.py --epochs 30 --support_img voc2012/JPEGImages/2007_000042.jpg --support_mask voc2012/SegmentationClass/2007_000042.png --query_img voc2012/JPEGImages/2007_000123.jpg
```

### 禁用自动推理

```powershell
conda activate yolo
python train.py --epochs 30 --run_inference False
```

### 保留旧 checkpoints

```powershell
conda activate yolo
python train.py --epochs 30 --clear_checkpoints False
```

---

## 性能指标

### 验证指标说明

| 指标 | 说明 | 范围 |
|------|------|------|
| **Train Loss** | 训练集上的 BCE Loss | 0 ~ +∞ |
| **Val Loss** | 验证集上的 BCE Loss | 0 ~ +∞ |
| **Val IoU** | 验证集上的交并比 | 0 ~ 1 |

### 预期性能

| 方法 | 1-shot mIoU | 5-shot mIoU |
|------|-------------|-------------|
| Prototype (本项目) | ~35-40% | ~45-50% |
| PANet | ~42% | ~52% |
| PFENet | ~61% | ~63% |

> 注：实际性能取决于训练 epoch 数和数据集划分

---

## 常见问题

### Q1: 如何查看训练进度？

**A**: 训练过程中会输出：
```
Epoch 5/50  train_loss: 0.6543  val_loss: 0.6123  val_iou: 0.2345
  保存最优模型: checkpoints/fold0_best.pt
```

### Q2: 最优模型和最后模型有什么区别？

**A**: 
- **最优模型** (`fold0_best.pt`): 验证 IoU 最高时的模型
- **最后模型** (`fold0_last.pt`): 训练结束时的模型
- 通常最优模型效果更好

### Q3: 如何只保存最优模型？

**A**: 
```powershell
python train.py --save_every 0  # 不保存中间模型
```

### Q4: 推理结果在哪里？

**A**: 训练完成后自动生成：
- `pred_mask.png`: 预测掩码
- `result_vis.png`: 可视化结果

---

## 更新记录

| 日期 | 更新内容 |
|------|----------|
| 2026-02-08 | 初始版本：基础训练功能 |
| 2026-02-08 | 新增：自动清理 checkpoints |
| 2026-02-08 | 新增：验证指标保存最优模型 |
| 2026-02-08 | 新增：训练后自动推理 |

---

**最后更新**: 2026-02-08
