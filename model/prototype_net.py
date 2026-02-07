"""
基于原型的 few-shot 分割：用 support 特征在 mask 内的均值作为前景原型，与 query 特征做相似度得到分割图。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import ResNet50Backbone


class PrototypeFewShotSeg(nn.Module):
    """
    - 用 backbone 提 support/query 特征。
    - 用 support mask 对 support 特征做 masked average 得到前景原型。
    - query 特征与原型做余弦相似度或点积，上采样到原图尺寸作为 logits。
    """

    def __init__(self, in_channels: int = 2048, mid_channels: int = 256, out_channels: int = 1):
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=True)
        # 用最后一层特征 C4 (2048)
        self.feat_dim = in_channels
        self.conv_reduce = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.mid_channels = mid_channels
        self.scale = 16  # C4 相对输入的下采样倍数

    def extract_feature(self, x: torch.Tensor) -> torch.Tensor:
        _, _, c3, c4 = self.backbone(x)
        return self.conv_reduce(c4)

    def compute_prototype(self, support_feat: torch.Tensor, support_mask: torch.Tensor) -> torch.Tensor:
        """
        support_feat: (B, C, H, W), support_mask: (B, 1, H, W) 二值
        返回 (B, C) 前景原型向量
        """
        B, C, H, W = support_feat.shape
        mask = F.interpolate(support_mask, size=(H, W), mode="bilinear", align_corners=False)
        mask = (mask > 0.5).float()
        area = mask.sum(dim=(2, 3)).clamp(min=1e-5)
        prototype = (support_feat * mask).sum(dim=(2, 3)) / area
        return prototype

    def segment_with_prototype(
        self, query_feat: torch.Tensor, prototype: torch.Tensor
    ) -> torch.Tensor:
        """
        query_feat: (B, C, H, W), prototype: (B, C)
        返回 (B, 1, H, W) logits
        """
        B, C, H, W = query_feat.shape
        p = prototype.unsqueeze(-1).unsqueeze(-1)
        logits = (query_feat * p).sum(dim=1, keepdim=True)
        return logits

    def forward(
        self,
        support_imgs: list,
        support_masks: list,
        query_imgs: list,
    ):
        """
        support_imgs/query_imgs: list of (1, 3, h, w)，长度 k_shot / n_query
        support_masks: list of (1, 1, h, w)
        返回 query 的 logits list，每个 (1, 1, H, W)
        """
        # 合并 support 为 batch
        sup_img = torch.cat(support_imgs, dim=0)
        sup_mask = torch.cat(support_masks, dim=0)
        sup_feat = self.extract_feature(sup_img)
        prototype = self.compute_prototype(sup_feat, sup_mask)
        # 多 shot：对多个 prototype 取平均
        prototype = prototype.mean(dim=0, keepdim=True)

        out_list = []
        for q_img in query_imgs:
            q_feat = self.extract_feature(q_img)
            logits = self.segment_with_prototype(q_feat, prototype)
            out_list.append(logits)
        return out_list
