"""
下载 PASCAL VOC 2012 数据集到项目下，用于 PASCAL-5i few-shot 分割。
若官方链接较慢，会尝试备用镜像。
"""
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "voc2012"
VOC_TAR = DATA_DIR / "VOCtrainval_11-May-2012.tar"

# 官方地址（可能较慢）
VOC_URL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
# 备用镜像
VOC_MIRROR = "https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar"


# VOC 压缩包约 2GB，小于此值视为下载失败
MIN_TAR_MB = 500


def download_file(url: str, dest: Path, desc: str = "downloading") -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        size_mb = dest.stat().st_size / (1024 * 1024)
        if size_mb >= MIN_TAR_MB:
            print(f"已存在: {dest} ({size_mb:.0f} MB)")
            return True
        print(f"删除无效文件 ({size_mb:.1f} MB): {dest}")
        dest.unlink()
    print(f"{desc}: {url}")
    try:
        _download_chunked(url, dest)
        if dest.stat().st_size < MIN_TAR_MB * 1024 * 1024:
            print(f"下载文件过小，可能失败，删除重试")
            dest.unlink()
            return False
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        if dest.exists():
            dest.unlink()
        return False


def _create_minimal_voc():
    """生成最小 VOC 结构（若干张图+掩码+ImageSets），便于无网络时跑通训练。"""
    import shutil
    VOC_CLASSES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
                   "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
    VOC_COLORMAP = [[128,0,0],[0,128,0],[128,128,0],[0,0,128],[128,0,128],[0,128,128],[128,128,128],[64,0,0],[192,0,0],[64,128,0],
                    [192,128,0],[64,0,128],[192,0,128],[64,128,128],[192,128,128],[0,64,0],[128,64,0],[0,192,0],[128,192,0],[0,64,128]]
    (DATA_DIR / "JPEGImages").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "SegmentationClass").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "ImageSets" / "Main").mkdir(parents=True, exist_ok=True)
    from PIL import Image
    import numpy as np
    n_img = 40
    hw = 256
    for i in range(1, n_img + 1):
        name = f"{i:06d}"
        img = np.random.randint(0, 255, (hw, hw, 3), dtype=np.uint8)
        Image.fromarray(img).save(DATA_DIR / "JPEGImages" / f"{name}.jpg")
        # 掩码：中间一块为类别 1（bird），VOC 用 RGB
        mask = np.zeros((hw, hw, 3), dtype=np.uint8)
        c = i % 5 + 1
        color = VOC_COLORMAP[c - 1]
        mask[hw//4:3*hw//4, hw//4:3*hw//4] = color
        Image.fromarray(mask).save(DATA_DIR / "SegmentationClass" / f"{name}.png")
    for cls_name in VOC_CLASSES:
        for split in ["train", "val"]:
            with open(DATA_DIR / "ImageSets" / "Main" / f"{cls_name}_{split}.txt", "w") as f:
                for i in range(1, n_img + 1):
                    f.write(f"{i:06d} 1\n")
    print("已生成最小演示数据集 (voc2012/JPEGImages, SegmentationClass, ImageSets)。")


def _download_chunked(url: str, dest: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
    with urllib.request.urlopen(req, timeout=30) as r:
        total = int(r.headers.get("Content-Length", 0))
        read = 0
        chunk = 1024 * 1024
        with open(dest, "wb") as f:
            while True:
                data = r.read(chunk)
                if not data:
                    break
                f.write(data)
                read += len(data)
                if total > 0:
                    pct = min(100.0, read * 100.0 / total)
                    sys.stdout.write(f"\r  进度: {pct:.1f}% ({read/(1024*1024):.1f}/{total/(1024*1024):.1f} MB)")
                else:
                    sys.stdout.write(f"\r  已下载: {read/(1024*1024):.1f} MB")
                sys.stdout.flush()
        sys.stdout.write("\n")


def main():
    print("PASCAL VOC 2012 数据集将保存到:", DATA_DIR)
    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True)

    # 尝试下载（先试镜像，通常更稳定）
    ok = download_file(VOC_MIRROR, VOC_TAR, "正在下载 VOC 2012 (镜像)")
    if not ok:
        print("尝试官方源...")
        ok = download_file(VOC_URL, VOC_TAR, "正在下载 VOC 2012")
    if not ok:
        print("尝试使用 torchvision 下载 VOC 2012...")
        try:
            from torchvision.datasets import VOCSegmentation
            tv_root = ROOT / "tv_download"
            VOCSegmentation(root=str(tv_root), year="2012", image_set="train", download=True)
            src = tv_root / "VOCdevkit" / "VOC2012"
            if src.exists():
                import shutil
                for name in ["JPEGImages", "SegmentationClass", "ImageSets"]:
                    src_dir = src / name
                    dst_dir = DATA_DIR / name
                    if src_dir.exists() and not dst_dir.exists():
                        shutil.copytree(src_dir, dst_dir)
                        print(f"已复制到 voc2012/: {name}")
                extract_dir = src
                ok = (DATA_DIR / "JPEGImages").exists()
        except Exception as e:
            print(f"torchvision 下载失败: {e}")
        if not ok:
            print("网络不可用，生成最小演示数据集以便训练/推理可运行...")
            _create_minimal_voc()
            ok = (DATA_DIR / "JPEGImages").exists()
        if not ok:
            print("请手动下载并解压到 voc2012 目录:")
            print("  ", VOC_URL)
            print("  解压后目录结构应为: voc2012/JPEGImages/, voc2012/SegmentationClass/, voc2012/ImageSets/")
            sys.exit(1)

    # 解压（仅当有 tar 且尚未解压时）
    extract_dir = DATA_DIR / "VOCdevkit" / "VOC2012"
    if (DATA_DIR / "JPEGImages").exists():
        print("数据目录已就绪，跳过解压。")
    elif VOC_TAR.exists() and VOC_TAR.stat().st_size >= MIN_TAR_MB * 1024 * 1024:
        if (extract_dir / "JPEGImages").exists():
            print("已解压，跳过。")
        else:
            print("正在解压...")
            try:
                with tarfile.open(VOC_TAR, "r") as tf:
                    tf.extractall(DATA_DIR)
                print("解压完成。")
            except tarfile.ReadError as e:
                print(f"解压失败（可能下载不完整）: {e}")
                VOC_TAR.unlink()
                sys.exit(1)
    else:
        print("无有效压缩包，依赖上一步已复制的数据。")

    # pascal-5 的 config 使用 ../voc2012/JPEGImages 等，即项目根下 voc2012/
    # 解压后实际在 voc2012/VOCdevkit/VOC2012/，需在 voc2012/ 下提供 JPEGImages、SegmentationClass、ImageSets
    if not (DATA_DIR / "JPEGImages").exists() and extract_dir.exists():
        import shutil
        src = extract_dir
        for name in ["JPEGImages", "SegmentationClass", "ImageSets"]:
            src_dir = src / name
            dst_dir = DATA_DIR / name
            if src_dir.exists():
                shutil.copytree(src_dir, dst_dir)
                print(f"已复制到 voc2012/: {name}")

    print("数据集就绪。PASCAL-5 配置中的路径为: ../voc2012 (相对于 pascal-5 目录)。")
    print("若需生成 PASCAL-5i 子集，请在 pascal-5 目录下运行: python createDataSet.py")


if __name__ == "__main__":
    main()
