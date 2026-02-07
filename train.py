"""
Few-shot 分割训练脚本：在 PASCAL-5i 上按 fold 训练，每 epoch 采样多个 episode。
"""
import argparse
from pathlib import Path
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
    p.add_argument("--save_every", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (CPU 训练会较慢)"))
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    print("加载数据集...")
    train_set = PASCAL5iDataset(
        root=args.data_root,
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

    print("构建模型...")
    model = PrototypeFewShotSeg().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss(reduction="mean")
    n_batches_per_epoch = (args.episodes + args.batch_episodes - 1) // args.batch_episodes
    print(f"开始训练: {args.epochs} epochs, 每 epoch {n_batches_per_epoch} 批\n")

    for epoch in range(args.epochs):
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
                    # logits (1,1,H,W), mask (1,1,h,w) 可能尺寸不同，上采样 logits 到 mask 尺寸
                    h, w = mask.shape[2], mask.shape[3]
                    logits_up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                    loss_batch += criterion(logits_up, mask)
            loss_batch = loss_batch / len(batch)
            loss_batch.backward()
            opt.step()
            total_loss += loss_batch.item()
            n_batches += 1
            # 每 25 批或最后一个 batch 打印一次，避免 CPU 时长时间无输出
            if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == n_batches_per_epoch:
                print(f"  Epoch {epoch+1}/{args.epochs}  batch {batch_idx+1}/{n_batches_per_epoch}  loss: {loss_batch.item():.4f}")
        avg = total_loss / max(n_batches, 1)
        print(f"Epoch {epoch+1}/{args.epochs}  avg_loss: {avg:.4f}")

        if (epoch + 1) % args.save_every == 0:
            ckpt = Path(args.save_dir) / f"fold{args.fold}_epoch{epoch+1}.pt"
            torch.save({"epoch": epoch + 1, "model": model.state_dict(), "opt": opt.state_dict()}, ckpt)
            print(f"  保存: {ckpt}")

    ckpt = Path(args.save_dir) / f"fold{args.fold}_last.pt"
    torch.save({"epoch": args.epochs, "model": model.state_dict(), "opt": opt.state_dict()}, ckpt)
    print(f"训练结束，最后模型: {ckpt}")


if __name__ == "__main__":
    main()
