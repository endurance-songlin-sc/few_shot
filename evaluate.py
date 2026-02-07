"""
在 PASCAL-5i 验证集上评估 few-shot 分割（mIoU）。
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import PASCAL5iDataset, get_pascal5i_fold_classes, collate_episode
from model import PrototypeFewShotSeg


def compute_iou(pred: np.ndarray, gt: np.ndarray, num_classes: int = 2) -> np.ndarray:
    """pred/gt: (H,W) 二值 0/1。返回 IoU 标量（前景类）。"""
    pred = pred.ravel()
    gt = gt.ravel()
    intersection = ((pred == 1) & (gt == 1)).sum()
    union = ((pred == 1) | (gt == 1)).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection) / float(union)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="voc2012")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--k_shot", type=int, default=1)
    p.add_argument("--n_episodes", type=int, default=200, help="验证 episode 数")
    p.add_argument("--no_cuda", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")

    val_set = PASCAL5iDataset(
        root=args.data_root,
        fold=args.fold,
        split="val",
        k_shot=args.k_shot,
        n_query=1,
        crop_size=417,
        episodes_per_epoch=args.n_episodes,
    )
    loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_episode,
    )

    model = PrototypeFewShotSeg().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=True)
    model.eval()

    ious = []
    with torch.no_grad():
        for batch in loader:
            ep = batch[0]
            sup_imgs = [t.to(device) for t in ep["support_imgs"]]
            sup_masks = [t.to(device) for t in ep["support_masks"]]
            q_imgs = [t.to(device) for t in ep["query_imgs"]]
            q_masks = ep["query_masks"][0]
            logits_list = model(support_imgs=sup_imgs, support_masks=sup_masks, query_imgs=q_imgs)
            logits = logits_list[0]
            h, w = q_masks.shape[2], q_masks.shape[3]
            logits_up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            pred = (torch.sigmoid(logits_up).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
            gt = q_masks.squeeze().cpu().numpy()
            iou = compute_iou(pred, gt)
            ious.append(iou)
    miou = np.mean(ious)
    print(f"Fold {args.fold}  mIoU: {miou:.4f}  (n={len(ious)})")


if __name__ == "__main__":
    main()
