import numpy as np
import cv2
import tifffile as tiff

def brightness_difference_16bit(gt, pred, win_size=11):
    """
    计算两张 16位 灰度图的亮度差异
    gt:   真值灰度图 (uint16, 0~65535)
    pred: 重建灰度图 (uint16, 0~65535)
    """
    # 确保数据类型为 float64 以防计算溢出，且尺寸一致
    assert gt.shape == pred.shape, "两张图尺寸必须一致"
    gt_f = gt.astype(np.float64)
    pred_f = pred.astype(np.float64)

    # ---------- 1. 全局平均亮度差 (bias) ----------
    mean_gt = gt_f.mean()
    mean_pred = pred_f.mean()
    bias = mean_pred - mean_gt          # 正: pred 偏亮; 负: pred 偏暗

    # ---------- 2. 平均绝对亮度差 ----------
    mae = np.abs(pred_f - gt_f).mean()

    # ---------- 3. SSIM 全局亮度分量 l ----------
    # 注意：16位图的最大值是 65535，所以 L=65535
    L = 65535
    C1 = (0.01 * L) ** 2
    l_global = (2 * mean_gt * mean_pred + C1) / (mean_gt**2 + mean_pred**2 + C1)

    # ---------- 4. SSIM 局部亮度分量图 ----------
    # 滤波需要 float32 或 float64
    mu_x = cv2.GaussianBlur(gt_f, (win_size, win_size), 1.5)
    mu_y = cv2.GaussianBlur(pred_f, (win_size, win_size), 1.5)
    l_map = (2 * mu_x * mu_y + C1) / (mu_x**2 + mu_y**2 + C1)
    l_mean = l_map.mean()
    l_min = l_map.min()

    return {
        "mean_gt": mean_gt,
        "mean_pred": mean_pred,
        "bias": bias,
        "mae": mae,
        "l_global": l_global,
        "l_mean": l_mean,
        "l_min": l_min,
        "l_map": l_map,
    }

# ===== 读取 16 位 TIFF 图片 =====
gt_path = r"D:\...\label_291.tiff"   # 你的路径
pred_path = r"D:\...\pred_291.tiff"   # 你的路径

# 使用 tifffile 读取，完美支持 16 位和中文路径
gt = tiff.imread(gt_path)
pred = tiff.imread(pred_path)

# 确保是单通道（有些 tiff 读出可能带多余通道）
if gt.ndim == 3: gt = gt[:, :, 0]
if pred.ndim == 3: pred = pred[:, :, 0]

print("读取成功! GT形状:", gt.shape, "数据类型:", gt.dtype)

# ===== 计算结果 =====
res = brightness_difference_16bit(gt, pred)

print(f"GT均值        = {res['mean_gt']:.2f}")
print(f"Pred均值      = {res['mean_pred']:.2f}")
print(f"亮度偏差bias  = {res['bias']:+.2f}  (正=pred偏亮)")
print(f"平均绝对差    = {res['mae']:.2f}")
print(f"全局亮度相似  = {res['l_global']:.4f}")
print(f"局部亮度均值  = {res['l_mean']:.4f}, 最小 = {res['l_min']:.4f}")

# ===== 可视化（需转成 8位 才能保存为 jpg/png） =====
# 1. 局部亮度相似度图 (l_map 本来就是 0~1)
l_vis = (res['l_map'] * 255).clip(0, 255).astype(np.uint8)
cv2.imwrite('l_map_16bit.png', l_vis)

# 2. 带符号差异图 (16位差值映射到 0~255)
diff = pred.astype(np.float64) - gt.astype(np.float64)
# 将差异拉伸到 0~255，128 为 0 差异
diff_vis = np.clip(diff / 256 + 128, 0, 255).astype(np.uint8)
cv2.imwrite('signed_diff_16bit.png', diff_vis)