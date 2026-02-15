"""
改进的基于原型的 few-shot 分割：
1. 多尺度特征融合（FPN 风格）
2. 更强的解码器
3. 背景原型
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import ResNet50Backbone


class FPN(nn.Module):
    """特征金字塔网络，融合多尺度特征"""
    
    def __init__(self, in_channels_list: list, out_channels: int = 256):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        
        for in_ch in in_channels_list:
            lateral = nn.Conv2d(in_ch, out_channels, 1)
            fpn_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            self.lateral_convs.append(lateral)
            self.fpn_convs.append(fpn_conv)
        
        self.out_channels = out_channels
    
    def forward(self, features: list) -> torch.Tensor:
        """
        features: [c1, c2, c3, c4] 从低层到高层
        返回融合后的特征，分辨率与 c3 相同
        """
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]
        
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="nearest"
            )
        
        outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]
        fused = outs[2]
        return fused


class Decoder(nn.Module):
    """分割解码器，逐步上采样恢复分辨率"""
    
    def __init__(self, in_channels: int = 256, hidden_channels: int = 128):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels + 1, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.pred = nn.Conv2d(hidden_channels // 2, 1, 1)
    
    def forward(self, feat: torch.Tensor, sim_map: torch.Tensor) -> torch.Tensor:
        """
        feat: (B, C, H, W) 查询特征
        sim_map: (B, 1, H, W) 相似度图
        返回 logits
        """
        x = torch.cat([feat, sim_map], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        logits = self.pred(x)
        return logits


class ImprovedPrototypeFewShotSeg(nn.Module):
    """
    改进的 Few-Shot 分割模型：
    1. 使用 FPN 融合多尺度特征
    2. 计算前景和背景原型
    3. 使用解码器细化分割结果
    """
    
    def __init__(
        self,
        backbone_channels: list = [256, 512, 1024, 2048],
        fpn_channels: int = 256,
        decoder_channels: int = 128,
    ):
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=True)
        self.fpn = FPN(backbone_channels, fpn_channels)
        self.decoder = Decoder(fpn_channels, decoder_channels)
        self.fpn_channels = fpn_channels
        
        self.temperature = nn.Parameter(torch.ones(1) * 10.0)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        c1, c2, c3, c4 = self.backbone(x)
        feat = self.fpn([c1, c2, c3, c4])
        return feat
    
    def compute_prototypes(
        self, support_feat: torch.Tensor, support_mask: torch.Tensor
    ) -> tuple:
        """
        计算前景和背景原型
        返回 (fg_proto, bg_proto)
        """
        B, C, H, W = support_feat.shape
        mask = F.interpolate(support_mask, size=(H, W), mode="bilinear", align_corners=False)
        fg_mask = (mask > 0.5).float()
        bg_mask = 1.0 - fg_mask
        
        fg_area = fg_mask.sum(dim=(2, 3)).clamp(min=1e-5)
        bg_area = bg_mask.sum(dim=(2, 3)).clamp(min=1e-5)
        
        fg_proto = (support_feat * fg_mask).sum(dim=(2, 3)) / fg_area
        bg_proto = (support_feat * bg_mask).sum(dim=(2, 3)) / bg_area
        
        return fg_proto, bg_proto
    
    def compute_similarity(
        self, query_feat: torch.Tensor, fg_proto: torch.Tensor, bg_proto: torch.Tensor
    ) -> torch.Tensor:
        """
        计算查询特征与原型的相似度
        返回前景相似度图
        """
        B, C, H, W = query_feat.shape
        
        query_norm = F.normalize(query_feat, dim=1)
        fg_norm = F.normalize(fg_proto, dim=1)
        bg_norm = F.normalize(bg_proto, dim=1)
        
        fg_sim = (query_norm * fg_norm.unsqueeze(-1).unsqueeze(-1)).sum(dim=1, keepdim=True)
        bg_sim = (query_norm * bg_norm.unsqueeze(-1).unsqueeze(-1)).sum(dim=1, keepdim=True)
        
        temp = self.temperature.abs().clamp(min=1.0, max=100.0)
        fg_sim = fg_sim * temp
        bg_sim = bg_sim * temp
        
        sim_map = fg_sim - bg_sim
        
        return sim_map
    
    def forward(
        self,
        support_imgs: list,
        support_masks: list,
        query_imgs: list,
    ):
        """
        support_imgs/query_imgs: list of (1, 3, h, w)
        support_masks: list of (1, 1, h, w)
        返回 query 的 logits list
        """
        sup_img = torch.cat(support_imgs, dim=0)
        sup_mask = torch.cat(support_masks, dim=0)
        sup_feat = self.extract_features(sup_img)
        
        fg_proto, bg_proto = self.compute_prototypes(sup_feat, sup_mask)
        fg_proto = fg_proto.mean(dim=0, keepdim=True)
        bg_proto = bg_proto.mean(dim=0, keepdim=True)
        
        out_list = []
        for q_img in query_imgs:
            q_feat = self.extract_features(q_img)
            sim_map = self.compute_similarity(q_feat, fg_proto, bg_proto)
            logits = self.decoder(q_feat, sim_map)
            out_list.append(logits)
        
        return out_list


PrototypeFewShotSeg = ImprovedPrototypeFewShotSeg
