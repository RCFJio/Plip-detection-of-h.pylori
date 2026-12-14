

import torch
import torch.nn as nn
import numpy as np

# ==========================================
# 1. UTILITY: GAUSSIAN TARGET GENERATION
# ==========================================
def draw_gaussian(heatmap, center, radius=2):
    """
    Draws a 2D Gaussian blob on the target heatmap.
    This softens the penalty for near-miss predictions and raises AP.
    
    heatmap: The initialized zero-tensor for the patch (e.g., 56x56)
    center: (x, y) coordinates on the DOWNSAMPLED grid
    radius: How far the Gaussian blur extends
    """
    diameter = 2 * radius + 1
    gaussian = np.zeros((diameter, diameter), dtype=np.float32)
    
    for i in range(diameter):
        for j in range(diameter):
            dist = (i - radius)**2 + (j - radius)**2
            sigma = diameter / 6.0 
            gaussian[i, j] = np.exp(-dist / (2 * sigma**2))

    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[0:2]

    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    if left == 0 and right == 0 and top == 0 and bottom == 0:
        return heatmap

    masked_heatmap = heatmap[y - top : y + bottom, x - left : x + right]
    masked_gaussian = gaussian[radius - top : radius + bottom, radius - left : radius + right]

    # Use np.maximum so overlapping bacterial blobs don't overwrite each other
    np.maximum(masked_heatmap, masked_gaussian, out=masked_heatmap)
    return heatmap

# ==========================================
# 2. THE CORE FOCAL LOSS
# ==========================================
def centernet_focal_loss(pred, target):
    """
    pred: predicted heatmap [Batch, Channels, Height, Width] (MUST have Sigmoid applied before passing)
    target: ground truth Gaussian heatmap [Batch, Channels, Height, Width]
    """
    # Clamp predictions to avoid log(0) exploding gradients
    pred = torch.clamp(pred, min=1e-4, max=1 - 1e-4)
    
    pos_inds = target.eq(1).float()
    neg_inds = target.lt(1).float()
    
    # The magic of CenterNet: reducing the penalty for pixels inside the Gaussian radius
    neg_weights = torch.pow(1 - target, 4) 
    
    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds
    
    num_pos = pos_inds.float().sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()
    
    if num_pos == 0:
        loss = -neg_loss
    else:
        loss = -(pos_loss + neg_loss) / num_pos
        
    return loss

# ==========================================
# 3. THE COMBINED MULTI-TASK LOSS
# ==========================================
class HpyLoriCombinedLoss(nn.Module):
    """
    Wraps the Detection Focal Loss and the Super-Resolution L1 Loss 
    into a single, balanced objective for the optimizer.
    """
    def __init__(self, sr_weight=0.1):
        super().__init__()
        # The weight determines how much attention the AI pays to reconstructing tissue
        # vs. finding the bacteria. 0.1 is standard for auxiliary tasks.
        self.sr_weight = sr_weight
        self.l1_loss = nn.L1Loss()

    def forward(self, pred_heatmaps, true_heatmaps, pred_sr, true_sr):
        # 1. Detection Loss
        loss_det = centernet_focal_loss(pred_heatmaps, true_heatmaps)
        
        # 2. Super-Resolution Loss
        loss_sr = self.l1_loss(pred_sr, true_sr)
        
        # 3. Total Weighted Loss
        total_loss = loss_det + (self.sr_weight * loss_sr)
        
        return total_loss, loss_det, loss_sr
