import torch
import torch.nn as nn
import math
from transformers import CLIPVisionModel

# ==========================================
# 1. ViTDet SimpleFPN (Stride 4 / P2 Level)
# ==========================================
class SimpleFPN_P2(nn.Module):
    """
    Adapted from Meta's ViTDet.
    Takes the 14x14 ViT output and upsamples it to 56x56.
    """
    def __init__(self, in_dim=768, out_dim=256):
        super().__init__()

        # 14x14 -> 28x28
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(in_dim, out_dim, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )

        # 28x28 -> 56x56
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(out_dim, out_dim, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )

        # smoothing
        self.out_conv = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.GELU()
        )

    def forward(self, x):
        x = self.up1(x)
        x = self.up2(x)
        x = self.out_conv(x)
        return x


# ==========================================
# 2. MAIN MODEL
# ==========================================
class SRIntegratedPLIP(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()

        # -------------------------------
        # 1. Backbone
        # -------------------------------
        self.backbone = CLIPVisionModel.from_pretrained("vinid/plip")
        for param in self.backbone.parameters():
            param.requires_grad = False

        hidden_dim = 768

        # -------------------------------
        # 2. SimpleFPN Neck
        # -------------------------------
        self.fpn_neck = SimpleFPN_P2(in_dim=hidden_dim, out_dim=256)

        # -------------------------------
        # 3. SR Head
        # -------------------------------
        self.sr_head = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 3, kernel_size=3, padding=1)
        )

        # -------------------------------
        # 4. Stronger Detection Head
        # -------------------------------
        self.det_head = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, num_classes, kernel_size=1)
        )

        # CenterNet bias initialization
        self._init_center_net_bias()

    def _init_center_net_bias(self, prior_prob=0.1):
        """
        Initialize final heatmap layer to predict low confidence initially.
        Good for CenterNet-style focal loss.
        """
        bias_value = -math.log((1 - prior_prob) / prior_prob)

        final_layer = self.det_head[-1]   # last Conv2d in Sequential
        nn.init.constant_(final_layer.weight, 0)
        nn.init.constant_(final_layer.bias, bias_value)

    def forward(self, x):
        # 1. Extract ViT hidden states
        outputs = self.backbone(pixel_values=x, output_hidden_states=True)
        hidden_states = outputs.hidden_states[-2]   # use second-last layer
        patch_tokens = hidden_states[:, 1:, :]      # remove CLS token

        # 2. Reshape tokens to spatial map
        B, N, C = patch_tokens.shape
        grid_size = int(math.sqrt(N))   # should be 14 for 224x224 input
        spatial_features = patch_tokens.permute(0, 2, 1).reshape(B, C, grid_size, grid_size)

        # 3. FPN neck -> 56x56 shared features
        shared_high_res_features = self.fpn_neck(spatial_features)

        # 4. SR output
        sr_output = self.sr_head(shared_high_res_features)

        # 5. Detection output
        heatmap_output = self.det_head(shared_high_res_features)
        heatmap_output = torch.sigmoid(heatmap_output)

        return heatmap_output, sr_output
