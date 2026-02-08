"""
PASCAL-5i 的 few-shot 分割数据集：按 episode 采样 (support, query)。
直接使用 VOC2012 的 JPEGImages、SegmentationClass 与 ImageSets/Main 的类别列表。
"""
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

# VOC 20 类（与 pascal-5 config 一致）
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
# SegmentationClass 中每类对应的 RGB（VOC 官方 colormap 前 20 个）
VOC_COLORMAP = [
    [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128], [128, 0, 128],
    [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0], [64, 128, 0],
    [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
    [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128],
]


def get_pascal5i_fold_classes():
    """返回 4 个 fold 的类别索引列表，每 fold 5 类。"""
    return [list(range(i * 5, (i + 1) * 5)) for i in range(4)]


def _rgb_to_class_mask(rgb: np.ndarray) -> np.ndarray:
    """VOC SegmentationClass 的 (H,W,3) RGB 转为 (H,W) 类索引，0=背景，1-20=类，255=忽略。"""
    h, w = rgb.shape[:2]
    out = np.zeros((h, w), dtype=np.int64)
    out[:] = 255
    for c, color in enumerate(VOC_COLORMAP):
        match = (rgb[..., 0] == color[0]) & (rgb[..., 1] == color[1]) & (rgb[..., 2] == color[2])
        out[match] = c + 1
    # 严格黑色为背景
    black = (rgb[..., 0] == 0) & (rgb[..., 1] == 0) & (rgb[..., 2] == 0)
    out[black] = 0
    return out


def _parse_voc_main_txt(txt_path: str) -> list:
    """解析 ImageSets/Main/xxx_train.txt 或 xxx_val.txt，返回含该类别的图片名列表。"""
    names = []
    if not os.path.isfile(txt_path):
        return names
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "1":
                names.append(parts[0])
    return names


class PASCAL5iDataset(Dataset):
    """
    PASCAL-5i 的 episode 数据集。
    - fold: 0,1,2,3，当前测试 fold；训练时用其余 3 个 fold 的类。
    - split: 'train' 或 'val'，指 VOC 的 train/val。
    - n_way: 每 episode 的类别数，通常 1。
    - k_shot: support 中每类的样本数。
    - n_query: 每个 episode 的 query 数量（默认 1）。
    - crop_size: 裁剪尺寸。
    """
    def __init__(
        self,
        root: str,
        fold: int,
        split: str = "train",
        n_way: int = 1,
        k_shot: int = 1,
        n_query: int = 1,
        crop_size: int = 417,
        episodes_per_epoch: int = 1000,
    ):
        self.root = Path(root).resolve()
        self.fold = fold
        self.split = split
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.crop_size = crop_size
        self.episodes_per_epoch = episodes_per_epoch

        self.img_dir = self.root / "JPEGImages"
        self.mask_dir = self.root / "SegmentationClass"
        self.sets_dir = self.root / "ImageSets" / "Main"

        folds = get_pascal5i_fold_classes()
        self.test_classes = folds[fold]
        self.train_classes = [c for c in range(20) if c not in self.test_classes]
        self.classes = self.train_classes if split == "train" else self.test_classes

        # 每个类别的图片名列表（仅该 split 且含该类）
        self.class_to_imgs = {}
        for c in self.classes:
            name = VOC_CLASSES[c]
            train_list = _parse_voc_main_txt(str(self.sets_dir / f"{name}_train.txt"))
            val_list = _parse_voc_main_txt(str(self.sets_dir / f"{name}_val.txt"))
            if split == "train":
                self.class_to_imgs[c] = train_list
            else:
                self.class_to_imgs[c] = val_list
            self.class_to_imgs[c] = [x for x in self.class_to_imgs[c] if self._has_mask(x)]

        self.valid_classes = [c for c in self.classes if len(self.class_to_imgs[c]) >= (k_shot + n_query)]
        if not self.valid_classes:
            raise RuntimeError(f"fold={fold} split={split}: 没有类别有至少 k_shot+n_query 张图")

    def _has_mask(self, name: str) -> bool:
        p = self.mask_dir / f"{name}.png"
        return p.exists()

    def _load_img(self, name: str) -> np.ndarray:
        path = self.img_dir / f"{name}.jpg"
        img = np.array(Image.open(str(path)).convert("RGB"))
        return img

    def _load_mask(self, name: str) -> np.ndarray:
        path = self.mask_dir / f"{name}.png"
        rgb = np.array(Image.open(str(path)).convert("RGB"))
        return _rgb_to_class_mask(rgb)

    def _random_crop(self, img: np.ndarray, mask: np.ndarray):
        h, w = img.shape[:2]
        if h <= self.crop_size and w <= self.crop_size:
            return img, mask
        th, tw = min(h, self.crop_size), min(w, self.crop_size)
        i = random.randint(0, h - th) if h > th else 0
        j = random.randint(0, w - tw) if w > tw else 0
        return img[i : i + th, j : j + tw], mask[i : i + th, j : j + tw]

    def __len__(self):
        return self.episodes_per_epoch

    def __getitem__(self, idx: int):
        # 采样 1 个类（n_way=1）
        c = random.choice(self.valid_classes)
        imgs = self.class_to_imgs[c]
        if len(imgs) < self.k_shot + self.n_query:
            # 有放回采样
            support_names = random.choices(imgs, k=self.k_shot)
            query_names = random.choices(imgs, k=self.n_query)
        else:
            chosen = random.sample(imgs, self.k_shot + self.n_query)
            support_names = chosen[: self.k_shot]
            query_names = chosen[self.k_shot : self.k_shot + self.n_query]

        support_imgs, support_masks = [], []
        for name in support_names:
            img = self._load_img(name)
            mask = self._load_mask(name)
            img, mask = self._random_crop(img, mask)
            sup_mask_binary = (mask == (c + 1)).astype(np.float32)
            support_imgs.append(img)
            support_masks.append(sup_mask_binary)

        query_imgs, query_masks = [], []
        for name in query_names:
            img = self._load_img(name)
            mask = self._load_mask(name)
            img, mask = self._random_crop(img, mask)
            q_mask_binary = (mask == (c + 1)).astype(np.float32)
            query_imgs.append(img)
            query_masks.append(q_mask_binary)

        # 转为 tensor，通道在前、归一化到 [0,1] 或 ImageNet 均值方差
        def to_tensor(imgs, masks):
            ims = []
            ms = []
            for img, m in zip(imgs, masks):
                img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                img = img.unsqueeze(0)  # (1, 3, H, W)
                m = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
                ims.append(img)
                ms.append(m)
            return ims, ms

        support_imgs, support_masks = to_tensor(support_imgs, support_masks)
        query_imgs, query_masks = to_tensor(query_imgs, query_masks)

        return {
            "support_imgs": support_imgs,
            "support_masks": support_masks,
            "query_imgs": query_imgs,
            "query_masks": query_masks,
            "class_id": c,
        }


def collate_episode(batch):
    """将 list of episode 整理成 batch：每个 episode 的 support/query 保持 list。"""
    return batch
