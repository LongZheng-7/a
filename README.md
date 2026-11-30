import cv2
import numpy as np

def brightness_difference(gt, pred, win_size=11):
    """
    计算两张灰度图的亮度差异
    gt:   真值灰度图 (uint8, 0~255)
    pred: 重建灰度图 (uint8, 0~255)
    返回字典，包含多种亮度差异指标
    """
    assert gt.shape == pred.shape, "两张图尺寸必须一致"

    gt_f   = gt.astype(np.float64)
    pred_f = pred.astype(np.float64)

    # ---------- 1. 全局平均亮度差 (bias) ----------
    mean_gt   = gt_f.mean()
    mean_pred = pred_f.mean()
    bias = mean_pred - mean_gt          # 正: pred 偏亮; 负: pred 偏暗

    # ---------- 2. 平均绝对亮度差 ----------
    mae = np.abs(pred_f - gt_f).mean()

    # ---------- 3. SSIM 全局亮度分量 l ----------
    C1 = (0.01 * 255) ** 2
    l_global = (2*mean_gt*mean_pred + C1) / (mean_gt**2 + mean_pred**2 + C1)

    # ---------- 4. SSIM 局部亮度分量图 ----------
    mu_x = cv2.GaussianBlur(gt_f,   (win_size, win_size), 1.5)
    mu_y = cv2.GaussianBlur(pred_f, (win_size, win_size), 1.5)
    l_map = (2*mu_x*mu_y + C1) / (mu_x**2 + mu_y**2 + C1)
    l_mean = l_map.mean()
    l_min  = l_map.min()

    return {
        "mean_gt":     mean_gt,
        "mean_pred":   mean_pred,
        "bias":        bias,        # 整体偏亮/偏暗
        "mae":         mae,         # 平均逐像素亮度差
        "l_global":    l_global,    # 全局亮度相似度 (0~1)
        "l_mean":      l_mean,      # 局部亮度相似度均值
        "l_min":       l_min,       # 最差局部亮度相似度
        "l_map":       l_map,       # 局部亮度相似度图，可可视化
    }


# ===== 使用示例 =====
gt   = cv2.imread('label.png', cv2.IMREAD_GRAYSCALE)
pred = cv2.imread('recon.png', cv2.IMREAD_GRAYSCALE)

if gt.shape != pred.shape:
    pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

res = brightness_difference(gt, pred)

print(f"GT均值       = {res['mean_gt']:.3f}")
print(f"Pred均值     = {res['mean_pred']:.3f}")
print(f"亮度偏差bias = {res['bias']:+.3f}   (正=pred偏亮)")
print(f"平均绝对差   = {res['mae']:.3f}")
print(f"全局亮度相似 = {res['l_global']:.4f}")
print(f"局部亮度均值 = {res['l_mean']:.4f}, 最小 = {res['l_min']:.4f}")

# 可视化局部亮度相似度图（越亮越接近1）
l_vis = (res['l_map'] * 255).clip(0, 255).astype(np.uint8)
cv2.imwrite('l_map.png', l_vis)

# 带符号差异图: 128=一致, >128 pred偏亮, <128 pred偏暗
signed = np.clip((pred.astype(np.float64) - gt) + 128, 0, 255).astype(np.uint8)
cv2.imwrite('signed_diff.png', signed)