"""
检查 support 和 query 图像，确保它们是同一类别
"""
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# 加载图像
support_img = Image.open('voc2012/JPEGImages/2007_000032.jpg')
support_mask = Image.open('voc2012/SegmentationClass/2007_000032.png').convert('RGB')
query_img = Image.open('voc2012/JPEGImages/2007_000039.jpg')
query_mask = Image.open('voc2012/SegmentationClass/2007_000039.png').convert('RGB')
pred_mask = Image.open('pred_mask.png')

# 显示
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].imshow(support_img)
axes[0, 0].set_title('Support Image (2007_000032)')
axes[0, 0].axis('off')

axes[0, 1].imshow(support_mask)
axes[0, 1].set_title('Support Mask')
axes[0, 1].axis('off')

axes[0, 2].axis('off')

axes[1, 0].imshow(query_img)
axes[1, 0].set_title('Query Image (2007_000039)')
axes[1, 0].axis('off')

axes[1, 1].imshow(query_mask)
axes[1, 1].set_title('Query Ground Truth Mask')
axes[1, 1].axis('off')

axes[1, 2].imshow(pred_mask, cmap='gray')
axes[1, 2].set_title('Predicted Mask')
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('check_images.png', dpi=150, bbox_inches='tight')
print("已保存 check_images.png")

# 打印掩码统计
pred = np.array(pred_mask)
print(f"\n预测掩码统计:")
print(f"  非零比例: {np.sum(pred > 0) / pred.size * 100:.2f}%")

# 检查 query 的真实掩码
query_mask_np = np.array(query_mask)
is_foreground = (query_mask_np[:, :, 0] > 0) | (query_mask_np[:, :, 1] > 0) | (query_mask_np[:, :, 2] > 0)
print(f"  Query GT 非零比例: {np.sum(is_foreground) / is_foreground.size * 100:.2f}%")
