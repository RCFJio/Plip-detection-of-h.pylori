import os
import glob
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


class AugmentedHistopathologyDataset(Dataset):
    def __init__(self, slice_dir, downsample_factor=4, is_training=True):
        self.image_dir = os.path.join(slice_dir, 'images')
        self.label_dir = os.path.join(slice_dir, 'labels')
        self.image_paths = sorted(
            p for ext in ('*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff')
            for p in glob.glob(os.path.join(self.image_dir, ext))
        )
        self.downsample_factor = downsample_factor

        # 1. Base Augmentations (Spatial & Color) - Applied to the RAW image
        if is_training:
            self.base_transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.3, hue=0.1, p=0.7),
            ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=True))
        else:
            self.base_transform = A.Compose(
                [],
                keypoint_params=A.KeypointParams(format='xy', remove_invisible=True)
            )

        # 2. Network Normalization - Applied ONLY to the model input
        self.norm_transform = A.Compose([
            A.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.image_paths)

    def _generate_gaussian_heatmap(self, target_size, points, sigma=1.0):
        h, w = target_size
        heatmap = np.zeros((h, w), dtype=np.float32)

        for cx, cy in points:
            scaled_cx = round(cx / self.downsample_factor)
            scaled_cy = round(cy / self.downsample_factor)

            if scaled_cx >= w or scaled_cy >= h or scaled_cx < 0 or scaled_cy < 0:
                continue

            radius = int(3 * sigma)
            x_min, x_max = max(0, scaled_cx - radius), min(w, scaled_cx + radius + 1)
            y_min, y_max = max(0, scaled_cy - radius), min(h, scaled_cy + radius + 1)

            x_grid, y_grid = np.meshgrid(np.arange(x_min, x_max), np.arange(y_min, y_max))
            gaussian = np.exp(-((x_grid - scaled_cx) ** 2 + (y_grid - scaled_cy) ** 2) / (2 * sigma ** 2))
            heatmap[y_min:y_max, x_min:x_max] = np.maximum(heatmap[y_min:y_max, x_min:x_max], gaussian)

        return torch.from_numpy(heatmap).unsqueeze(0)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(self.label_dir, f"{base_name}.txt")

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        points = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    cx, cy = map(float, line.strip().split())
                    points.append([cx, cy])

        # Apply physical rotations/colors to the raw image first
        transformed = self.base_transform(image=image, keypoints=points)
        aug_img = transformed['image']
        aug_pts = transformed['keypoints']

        # Dynamic target size (h, w) for heatmap and (w, h) for cv2.resize
        img_h, img_w = aug_img.shape[:2]
        target_h = img_h // self.downsample_factor
        target_w = img_w // self.downsample_factor

        # Create the True SR Target (Scale 0-1, NOT normalized)
        sr_img_np = cv2.resize(aug_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        sr_tensor = torch.from_numpy(sr_img_np).permute(2, 0, 1).float() / 255.0

        # Create the Model Input (Normalized for PLIP)
        norm_transformed = self.norm_transform(image=aug_img)
        img_tensor = norm_transformed['image']

        # Generate Heatmap
        heatmap_tensor = self._generate_gaussian_heatmap((target_h, target_w), aug_pts, sigma=1.0)

        return img_tensor, heatmap_tensor, sr_tensor