"""
Few-shot 分割训练脚本：在 PASCAL-5i 上按 fold 训练，每 epoch 采样多个 episode。
增强功能：
1. 训练前清空 checkpoints 目录
2. 基于验证指标保存最优模型
3. 训练完成后自动推理
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import PASCAL5iDataset, collate_episode
from model import PrototypeFewShotSeg


def parse_args():
    p = argparse.ArgumentParser(description="Few-shot 分割训练")
    p.add_argument("--data_root", type=str, default="voc2012", help="VOC2012 根目录")
    p.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3], help="测试 fold，训练用其余类")
    p.add_argument("--k_shot", type=int, default=1, help="support 每类样本数")
    p.add_argument("--n_query", type=int, default=1, help="每 episode query 数")
    p.add_argument("--crop_size", type=int, default=417)
    p.add_argument("--episodes", type=int, default=500, help="每 epoch episode 数")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_episodes", type=int, default=4, help="每批 episode 数（每个 episode 独立）")
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--save_every", type=int, default=10, help="每 N 轮保存一次中间模型（0 表示不保存中间模型）")
    p.add_argument("--device", type=str, default="cuda", help="cuda 或 cpu，默认 cuda")
    p.add_argument("--clear_checkpoints", action="store_true", default=True, help="训练前清空 checkpoints 目录")
    p.add_argument("--val_episodes", type=int, default=100, help="每轮验证的 episode 数")
    p.add_argument("--run_inference", action="store_true", default=True, help="训练后自动运行推理")
    p.add_argument("--support_img", type=str, default="voc2012/JPEGImages/2007_000032.jpg", help="推理用的 support 图像")
    p.add_argument("--support_mask", type=str, default="voc2012/SegmentationClass/2007_000032.png", help="推理用的 support 掩码")
    p.add_argument("--query_img", type=str, default="voc2012/JPEGImages/2007_000033.jpg", help="推理用的 query 图像")
    p.add_argument("--output", type=str, default="pred_mask.png", help="推理输出路径")
    p.add_argument("--vis", type=str, default="result_vis.png", help="推理可视化路径")
    return p.parse_args()


def clear_checkpoints(save_dir: Path):
    """清空 checkpoints 目录"""
    if save_dir.exists():
        print(f"清空 checkpoints 目录: {save_dir}")
        shutil.rmtree(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"创建新的 checkpoints 目录: {save_dir}")


def validate(model, val_loader, device, criterion, n_batches):
    """验证模型，返回平均损失和 IoU"""
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    n_samples = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx >= n_batches:
                break
                
            for ep in batch:
                sup_imgs = [t.to(device) for t in ep["support_imgs"]]
                sup_masks = [t.to(device) for t in ep["support_masks"]]
                q_imgs = [t.to(device) for t in ep["query_imgs"]]
                q_masks = [t.to(device) for t in ep["query_masks"]]
                
                logits_list = model(support_imgs=sup_imgs, support_masks=sup_masks, query_imgs=q_imgs)
                
                for logits, mask in zip(logits_list, q_masks):
                    h, w = mask.shape[2], mask.shape[3]
                    logits_up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                    
                    # 计算损失
                    loss = criterion(logits_up, mask)
                    total_loss += loss.item()
                    
                    # 计算 IoU
                    pred = (torch.sigmoid(logits_up) > 0.5).float()
                    intersection = (pred * mask).sum()
                    union = ((pred + mask) > 0).float().sum()
                    iou = (intersection / (union + 1e-8)).item()
                    total_iou += iou
                    n_samples += 1
    
    avg_loss = total_loss / max(n_samples, 1)
    avg_iou = total_iou / max(n_samples, 1)
    
    return avg_loss, avg_iou


def save_checkpoint(save_dir: Path, fold: int, epoch: int, model, opt, is_best=False):
    """保存模型检查点"""
    if is_best:
        ckpt = save_dir / f"fold{fold}_best.pt"
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "is_best": True
        }, str(ckpt))
        print(f"  保存最优模型: {ckpt}")
    else:
        ckpt = save_dir / f"fold{fold}_epoch{epoch}.pt"
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict()
        }, str(ckpt))
        print(f"  保存中间模型: {ckpt}")


def run_inference(checkpoint_path: Path, args):
    """训练完成后运行推理"""
    print("\n" + "="*60)
    print("开始自动推理...")
    print("="*60)
    
    cmd = [
        sys.executable, "inference.py",
        "--checkpoint", str(checkpoint_path),
        "--support_img", args.support_img,
        "--support_mask", args.support_mask,
        "--query_img", args.query_img,
        "--output", args.output,
        "--vis", args.vis
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        print(result.stdout)
        if result.stderr:
            print("推理警告/错误:", result.stderr)
        print("="*60)
        print("推理完成!")
        print(f"  预测掩码: {args.output}")
        print(f"  可视化: {args.vis}")
        return True
    except subprocess.TimeoutExpired:
        print("推理超时!")
        return False
    except Exception as e:
        print(f"推理失败: {e}")
        return False


def main():
    args = parse_args()
    start_time = time.time()
    
    # 设备：显式指定或自动选择
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}  |  CUDA 可用: {torch.cuda.is_available()}", end="")
    if torch.cuda.is_available():
        print(f"  |  CUDA 版本: {torch.version.cuda}  |  设备: {torch.cuda.get_device_name(0)}")
    else:
        print("  (若需 GPU 请安装 CUDA 版 PyTorch)")
    print(f"使用设备: {device}\n")
    
    # 解析为绝对路径
    data_root = str(Path(args.data_root).resolve())
    save_dir = Path(args.save_dir).resolve()
    
    # 清空 checkpoints 目录
    if args.clear_checkpoints:
        clear_checkpoints(save_dir)
    else:
        save_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载训练集
    print("加载训练数据集...")
    train_set = PASCAL5iDataset(
        root=data_root,
        fold=args.fold,
        split="train",
        k_shot=args.k_shot,
        n_query=args.n_query,
        crop_size=args.crop_size,
        episodes_per_epoch=args.episodes,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_episodes,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_episode,
    )
    
    # 加载验证集
    print("加载验证数据集...")
    val_set = PASCAL5iDataset(
        root=data_root,
        fold=args.fold,
        split="val",
        k_shot=args.k_shot,
        n_query=args.n_query,
        crop_size=args.crop_size,
        episodes_per_epoch=args.val_episodes,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_episodes,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_episode,
    )
    
    print("构建模型...")
    model = PrototypeFewShotSeg().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss(reduction="mean")
    n_batches_per_epoch = (args.episodes + args.batch_episodes - 1) // args.batch_episodes
    
    print(f"\n开始训练: {args.epochs} epochs, 每 epoch {n_batches_per_epoch} 批")
    print(f"验证: 每轮 {args.val_episodes} episodes")
    print("="*60 + "\n")
    
    best_iou = 0.0
    best_epoch = 0
    training_history = []
    
    for epoch in range(args.epochs):
        # 训练阶段
        model.train()
        total_loss = 0.0
        n_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            opt.zero_grad()
            loss_batch = 0.0
            
            for ep in batch:
                sup_imgs = [t.to(device) for t in ep["support_imgs"]]
                sup_masks = [t.to(device) for t in ep["support_masks"]]
                q_imgs = [t.to(device) for t in ep["query_imgs"]]
                q_masks = [t.to(device) for t in ep["query_masks"]]
                
                logits_list = model(support_imgs=sup_imgs, support_masks=sup_masks, query_imgs=q_imgs)
                
                for logits, mask in zip(logits_list, q_masks):
                    h, w = mask.shape[2], mask.shape[3]
                    logits_up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                    loss_batch += criterion(logits_up, mask)
            
            loss_batch = loss_batch / len(batch)
            loss_batch.backward()
            opt.step()
            total_loss += loss_batch.item()
            n_batches += 1
            
            # 每 25 批打印一次
            if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == n_batches_per_epoch:
                print(f"  Epoch {epoch+1}/{args.epochs}  batch {batch_idx+1}/{n_batches_per_epoch}  loss: {loss_batch.item():.4f}")
        
        train_loss = total_loss / max(n_batches, 1)
        
        # 验证阶段
        val_loss, val_iou = validate(model, val_loader, device, criterion, 
                                     n_batches=(args.val_episodes + args.batch_episodes - 1) // args.batch_episodes)
        
        print(f"Epoch {epoch+1}/{args.epochs}  train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}  val_iou: {val_iou:.4f}")
        
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_iou': val_iou
        })
        
        # 保存最优模型
        if val_iou > best_iou:
            best_iou = val_iou
            best_epoch = epoch + 1
            save_checkpoint(save_dir, args.fold, epoch + 1, model, opt, is_best=True)
        
        # 定期保存中间模型
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            save_checkpoint(save_dir, args.fold, epoch + 1, model, opt, is_best=False)
    
    # 保存最终模型
    final_ckpt = save_dir / f"fold{args.fold}_last.pt"
    torch.save({
        "epoch": args.epochs,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "best_iou": best_iou,
        "best_epoch": best_epoch,
        "history": training_history
    }, str(final_ckpt))
    
    # 训练总结
    elapsed = time.time() - start_time
    print("\n" + "="*60)
    print("训练完成!")
    print("="*60)
    print(f"总耗时: {elapsed/60:.1f} 分钟")
    print(f"最优模型: Epoch {best_epoch}, IoU = {best_iou:.4f}")
    print(f"最终模型: {final_ckpt}")
    print(f"最优模型: {save_dir / f'fold{args.fold}_best.pt'}")
    
    # 保存训练日志
    log_file = save_dir / f"training_log_fold{args.fold}.txt"
    with open(log_file, 'w') as f:
        f.write(f"Training Log - Fold {args.fold}\n")
        f.write(f"="*60 + "\n")
        f.write(f"Total epochs: {args.epochs}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best IoU: {best_iou:.4f}\n")
        f.write(f"Total time: {elapsed/60:.1f} minutes\n\n")
        f.write("Epoch History:\n")
        f.write(f"{'Epoch':<8}{'Train Loss':<12}{'Val Loss':<12}{'Val IoU':<12}\n")
        for h in training_history:
            f.write(f"{h['epoch']:<8}{h['train_loss']:<12.4f}{h['val_loss']:<12.4f}{h['val_iou']:<12.4f}\n")
    print(f"训练日志: {log_file}")
    
    # 自动运行推理
    if args.run_inference:
        best_ckpt = save_dir / f"fold{args.fold}_best.pt"
        if best_ckpt.exists():
            run_inference(best_ckpt, args)
        else:
            run_inference(final_ckpt, args)


if __name__ == "__main__":
    main()
