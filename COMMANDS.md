# Few-shot 分割 · 训练与推理命令 (Windows)

> 本项目在 Windows + Conda 环境下测试通过  
> PyTorch 2.6.0 + CUDA 12.6 + RTX 3080

---

## 环境准备

```powershell
# 激活 conda 环境
conda activate yolo

# 验证环境
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## 数据集

当前已配置官方 VOC2012 数据集：
- **图像**: 17,125 张 (JPEGImages/)
- **分割掩码**: 2,913 张 (SegmentationClass/)
- **命名格式**: `2007_XXXXXX.jpg`

如需重新解压数据集：
```powershell
python extract_and_setup_voc.py
```

---

## 训练

### 快速测试（推荐先跑这个）
```powershell
conda activate yolo; python train.py --epochs 10 --episodes 200 --device cuda --save_dir checkpoints --save_every 5
```

### 完整训练
```powershell
conda activate yolo; python train.py --epochs 50 --episodes 500 --device cuda --data_root voc2012 --save_dir checkpoints --save_every 10
```

### 参数说明
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--epochs` | 训练轮数 | 50 |
| `--episodes` | 每 epoch 的 episode 数 | 500 |
| `--device` | 计算设备 (cuda/cpu) | 自动检测 |
| `--save_dir` | 模型保存目录 | checkpoints |
| `--save_every` | 每 N 轮保存一次 | 10 |

### 训练输出
- 最终模型: `checkpoints/fold0_last.pt`
- 中间模型: `checkpoints/fold0_epoch{N}.pt`

---

## 推理

### 基础推理
```powershell
conda activate yolo; python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000032.jpg --support_mask voc2012/SegmentationClass/2007_000032.png --query_img voc2012/JPEGImages/2007_000039.jpg --output pred_mask.png
```

### 推理并保存可视化
```powershell
conda activate yolo; python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000032.jpg --support_mask voc2012/SegmentationClass/2007_000032.png --query_img voc2012/JPEGImages/2007_000039.jpg --output pred_mask.png --vis result_vis.png
```

### 输出文件
- `pred_mask.png`：二值预测掩码
- `result_vis.png`：可视化结果（左 Query 原图、中 预测掩码、右 叠加图）

---

## 示例图像

### 有分割标注的图像（可用于 support）
```
voc2012/JPEGImages/2007_000032.jpg
voc2012/JPEGImages/2007_000039.jpg
voc2012/JPEGImages/2007_000042.jpg
voc2012/JPEGImages/2007_000061.jpg
voc2012/JPEGImages/2007_000063.jpg
voc2012/JPEGImages/2007_000068.jpg
```

### 任意图像（可用于 query）
```
voc2012/JPEGImages/2007_000027.jpg
voc2012/JPEGImages/2007_000033.jpg
voc2012/JPEGImages/2007_000042.jpg
```

---

## 完整流程示例

```powershell
# 1. 激活环境
conda activate yolo

# 2. 训练（快速测试版）
python train.py --epochs 10 --episodes 200 --device cuda --save_dir checkpoints --save_every 5

# 3. 推理
python inference.py --checkpoint checkpoints/fold0_last.pt --support_img voc2012/JPEGImages/2007_000032.jpg --support_mask voc2012/SegmentationClass/2007_000032.png --query_img voc2012/JPEGImages/2007_000039.jpg --output pred_mask.png --vis result_vis.png
```

---

## 注意事项

1. **Windows PowerShell 使用分号 `;` 分隔命令**，不支持 `&&`
2. **Support 图像必须有对应的分割掩码**（在 SegmentationClass/ 目录中）
3. **Query 图像可以是任意图像**（包括没有分割标注的）
4. **图像命名格式**: VOC2012 使用 `2007_XXXXXX.jpg` 格式，不是 `000001.jpg`
