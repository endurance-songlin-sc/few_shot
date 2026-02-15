"""
Few-shot 分割推理：给定 support (图像+掩码) 和 query 图像，预测 query 的分割掩码。
支持从 PASCAL-5i 读图或从本地路径读图。
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import ImprovedPrototypeFewShotSeg


def parse_args():
    p = argparse.ArgumentParser(description="Few-shot 分割推理")
    p.add_argument("--checkpoint", type=str, required=True, help="模型权重 .pt 路径")
    p.add_argument("--support_img", type=str, nargs="+", help="support 图像路径（可多张）")
    p.add_argument("--support_mask", type=str, nargs="+", help="support 二值掩码路径，与 support_img 一一对应")
    p.add_argument("--query_img", type=str, required=True, help="query 图像路径")
    p.add_argument("--output", type=str, default="pred_mask.png", help="预测掩码保存路径")
    p.add_argument("--vis", type=str, default="", help="可视化图保存路径，留空则不画")
    p.add_argument("--no_cuda", action="store_true", help="禁用 GPU")
    return p.parse_args()


def load_image(path: str) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"))
    x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return x


def load_mask(path: str) -> torch.Tensor:
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[:, :, 0]
    m = (m > 127).astype(np.float32)
    return torch.from_numpy(m).float().unsqueeze(0).unsqueeze(0)


def main():
    args = parse_args()
    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")

    if not args.support_img or not args.support_mask:
        raise SystemExit("请指定 --support_img 和 --support_mask（数量一致）")
    if len(args.support_img) != len(args.support_mask):
        raise SystemExit("--support_img 与 --support_mask 数量需一致")

    model = ImprovedPrototypeFewShotSeg().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
    else:
        model.load_state_dict(ckpt, strict=True)
    model.eval()

    support_imgs = [load_image(p).to(device) for p in args.support_img]
    support_masks = [load_mask(p).to(device) for p in args.support_mask]
    query_img = load_image(args.query_img).to(device)

    with torch.no_grad():
        logits_list = model(
            support_imgs=support_imgs,
            support_masks=support_masks,
            query_imgs=[query_img],
        )
    logits = logits_list[0]

    # 上采样到 query 原图尺寸
    q_path = args.query_img
    q_pil = Image.open(q_path)
    h, w = q_pil.size[1], q_pil.size[0]
    logits_up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    pred = (torch.sigmoid(logits_up).squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred).save(out_path)
    print(f"预测掩码已保存: {out_path}")

    if args.vis:
        import matplotlib.pyplot as plt
        q_img = np.array(Image.open(q_path).convert("RGB"))
        pred_3 = np.stack([pred, pred, pred], axis=-1)
        overlay = (q_img * 0.5 + pred_3 * 0.5).astype(np.uint8)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(q_img); axes[0].set_title("Query"); axes[0].axis("off")
        axes[1].imshow(pred, cmap="gray"); axes[1].set_title("Pred Mask"); axes[1].axis("off")
        axes[2].imshow(overlay); axes[2].set_title("Overlay"); axes[2].axis("off")
        plt.tight_layout()
        vis_path = Path(args.vis)
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(vis_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"可视化已保存: {vis_path}")


if __name__ == "__main__":
    main()
