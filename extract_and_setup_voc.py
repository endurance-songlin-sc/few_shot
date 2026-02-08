"""
解压 archive.zip 并设置 VOC2012 数据集
替换之前自动生成的演示数据
"""
import os
import sys
import zipfile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE_ZIP = ROOT / "archive.zip"
DATA_DIR = ROOT / "voc2012"
TEMP_DIR = ROOT / "temp_extract"


def print_header(title):
    """打印标题"""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def check_archive():
    """检查压缩包"""
    if not ARCHIVE_ZIP.exists():
        print(f"✗ 找不到文件: {ARCHIVE_ZIP}")
        return False
    
    size_mb = ARCHIVE_ZIP.stat().st_size / (1024 * 1024)
    print(f"✓ 找到压缩包: {ARCHIVE_ZIP}")
    print(f"  文件大小: {size_mb:.1f} MB")
    
    # 检查是否是有效的zip文件
    try:
        with zipfile.ZipFile(ARCHIVE_ZIP, 'r') as zf:
            file_list = zf.namelist()
            print(f"  包含文件数: {len(file_list)}")
            
            # 检查是否包含 VOC2012 相关文件
            voc_files = [f for f in file_list if 'VOC' in f or 'voc' in f]
            if voc_files:
                print(f"  VOC相关文件: {len(voc_files)} 个")
                print(f"  样本文件: {voc_files[:3]}")
            return True
    except zipfile.BadZipFile:
        print("✗ 无效的zip文件")
        return False


def extract_archive():
    """解压压缩包"""
    print_header("解压 archive.zip")
    
    # 清理临时目录
    if TEMP_DIR.exists():
        print("清理旧的临时目录...")
        shutil.rmtree(TEMP_DIR)
    
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    
    try:
        print("正在解压 (这可能需要几分钟)...")
        with zipfile.ZipFile(ARCHIVE_ZIP, 'r') as zf:
            # 显示进度
            total = len(zf.namelist())
            for i, member in enumerate(zf.namelist(), 1):
                zf.extract(member, TEMP_DIR)
                if i % 100 == 0 or i == total:
                    sys.stdout.write(f"\r  进度: {i}/{total} ({i*100/total:.1f}%)")
                    sys.stdout.flush()
        print()  # 换行
        print("✓ 解压完成")
        return True
        
    except Exception as e:
        print(f"\n✗ 解压失败: {e}")
        return False


def find_voc_directory():
    """在解压后的目录中查找 VOC2012 目录"""
    print_header("查找 VOC2012 目录")
    
    # 可能的目录结构
    possible_paths = [
        TEMP_DIR / "VOCdevkit" / "VOC2012",
        TEMP_DIR / "VOC2012",
        TEMP_DIR / "voc2012",
    ]
    
    # 搜索所有子目录
    for path in TEMP_DIR.rglob("*"):
        if path.is_dir() and path.name in ["VOC2012", "voc2012"]:
            # 检查是否包含必要的子目录
            if (path / "JPEGImages").exists():
                print(f"✓ 找到 VOC2012 目录: {path}")
                return path
    
    # 检查预设路径
    for path in possible_paths:
        if path.exists():
            print(f"✓ 找到 VOC2012 目录: {path}")
            return path
    
    # 列出临时目录内容供调试
    print("临时目录内容:")
    for item in TEMP_DIR.iterdir():
        print(f"  {item.name}")
        if item.is_dir():
            for subitem in item.iterdir():
                print(f"    {subitem.name}")
    
    return None


def backup_old_voc():
    """备份旧的 voc2012 目录"""
    if DATA_DIR.exists():
        backup_dir = ROOT / "voc2012_backup_generated"
        print(f"备份旧的 voc2012 到: {backup_dir}")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.move(DATA_DIR, backup_dir)
        return True
    return False


def setup_voc_dataset(source_dir):
    """设置 VOC 数据集"""
    print_header("设置 VOC2012 数据集")
    
    # 备份旧数据
    backup_old_voc()
    
    # 创建新目录
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # 需要复制的目录
    required_dirs = ["JPEGImages", "SegmentationClass", "ImageSets", "Annotations"]
    optional_dirs = ["SegmentationObject"]
    
    print("\n复制必要目录:")
    for name in required_dirs:
        src = source_dir / name
        dst = DATA_DIR / name
        
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            file_count = len(list(dst.rglob("*")))
            print(f"  ✓ {name}/ ({file_count} 项)")
        else:
            print(f"  ✗ {name}/ (不存在)")
    
    print("\n复制可选目录:")
    for name in optional_dirs:
        src = source_dir / name
        dst = DATA_DIR / name
        
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            file_count = len(list(dst.rglob("*")))
            print(f"  ✓ {name}/ ({file_count} 项)")
        else:
            print(f"  - {name}/ (不存在，跳过)")
    
    return True


def validate_dataset():
    """验证数据集"""
    print_header("验证数据集")
    
    jpeg_dir = DATA_DIR / "JPEGImages"
    seg_dir = DATA_DIR / "SegmentationClass"
    
    results = {}
    
    # 检查目录存在性
    for name in ["JPEGImages", "SegmentationClass", "ImageSets"]:
        path = DATA_DIR / name
        exists = path.exists()
        results[name] = "✓" if exists else "✗"
        if not exists:
            print(f"✗ {name}/ 目录不存在")
    
    # 统计文件
    if jpeg_dir.exists():
        jpg_files = list(jpeg_dir.glob("*.jpg"))
        n_jpg = len(jpg_files)
        results["n_jpg"] = n_jpg
        print(f"\n图像统计:")
        print(f"  JPEGImages: {n_jpg} 张 .jpg 文件")
        
        # 显示样本
        if n_jpg > 0:
            print(f"\n样本图像:")
            for img in sorted(jpg_files)[:5]:
                print(f"  - {img.name}")
    
    if seg_dir.exists():
        png_files = list(seg_dir.glob("*.png"))
        n_png = len(png_files)
        results["n_png"] = n_png
        print(f"\n掩码统计:")
        print(f"  SegmentationClass: {n_png} 张 .png 文件")
    
    # 检查 ImageSets
    seg_set_dir = DATA_DIR / "ImageSets" / "Segmentation"
    if seg_set_dir.exists():
        train_txt = seg_set_dir / "train.txt"
        val_txt = seg_set_dir / "val.txt"
        
        print(f"\n数据集划分:")
        if train_txt.exists():
            with open(train_txt) as f:
                n_train = len([l for l in f if l.strip()])
            print(f"  train.txt: {n_train} 个样本")
            results["n_train"] = n_train
        
        if val_txt.exists():
            with open(val_txt) as f:
                n_val = len([l for l in f if l.strip()])
            print(f"  val.txt: {n_val} 个样本")
            results["n_val"] = n_val
    
    # 验证
    print(f"\n验证结果:")
    all_valid = True
    
    if results.get("n_jpg", 0) < 1000:
        print(f"  ✗ 图像数量不足: {results.get('n_jpg', 0)} 张 (期望 > 1000)")
        all_valid = False
    else:
        print(f"  ✓ 图像数量正常: {results.get('n_jpg', 0)} 张")
    
    if results.get("n_png", 0) < 1000:
        print(f"  ✗ 掩码数量不足: {results.get('n_png', 0)} 张")
        all_valid = False
    else:
        print(f"  ✓ 掩码数量正常: {results.get('n_png', 0)} 张")
    
    return all_valid, results


def cleanup():
    """清理临时文件"""
    print_header("清理临时文件")
    
    if TEMP_DIR.exists():
        print(f"删除临时目录: {TEMP_DIR}")
        shutil.rmtree(TEMP_DIR)
    
    # 询问是否删除压缩包
    if ARCHIVE_ZIP.exists():
        size_mb = ARCHIVE_ZIP.stat().st_size / (1024 * 1024)
        print(f"\n压缩包仍保留: {ARCHIVE_ZIP} ({size_mb:.1f} MB)")
        print("如需删除以节省空间，请手动删除")


def show_final_structure():
    """显示最终目录结构"""
    print_header("最终目录结构")
    
    for item in sorted(DATA_DIR.iterdir()):
        if item.is_dir():
            files = list(item.rglob("*"))
            file_count = len([f for f in files if f.is_file()])
            print(f"  voc2012/{item.name}/ ({file_count} 个文件)")


def main():
    print_header("VOC2012 数据集解压和设置")
    
    # 1. 检查压缩包
    if not check_archive():
        sys.exit(1)
    
    # 2. 解压
    if not extract_archive():
        sys.exit(1)
    
    # 3. 查找 VOC 目录
    voc_dir = find_voc_directory()
    if not voc_dir:
        print("\n✗ 无法找到 VOC2012 目录")
        print("请检查压缩包内容是否正确")
        sys.exit(1)
    
    # 4. 设置数据集
    if not setup_voc_dataset(voc_dir):
        print("\n✗ 设置数据集失败")
        sys.exit(1)
    
    # 5. 验证
    is_valid, stats = validate_dataset()
    
    # 6. 清理
    cleanup()
    
    # 7. 显示结果
    show_final_structure()
    
    # 最终结果
    print_header("设置完成")
    if is_valid:
        print("✓ VOC2012 数据集设置成功!")
        print(f"\n数据集统计:")
        print(f"  - 图像: {stats.get('n_jpg', 0)} 张")
        print(f"  - 掩码: {stats.get('n_png', 0)} 张")
        print(f"  - 训练集: {stats.get('n_train', 0)} 个样本")
        print(f"  - 验证集: {stats.get('n_val', 0)} 个样本")
        print(f"\n数据集路径: {DATA_DIR}")
        print("\n现在可以开始训练了!")
    else:
        print("⚠ 数据集已设置，但验证未完全通过")
        print("请检查上述输出了解详情")


if __name__ == "__main__":
    main()
