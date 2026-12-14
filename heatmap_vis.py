"""
Tiled heatmap & SR visualization for SRIntegratedPLIP on large images.

Usage:
    python visualize_heatmap.py --checkpoint best.safetensors --images large_img.png
    python visualize_heatmap.py --checkpoint best.safetensors --images large_img.png --save-heatmap-only
    python visualize_heatmap.py --checkpoint best.safetensors --images slide.tif --stride 112 --save-overlay-only

Assumes the model classes are saved in model_o.py next to this script.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # works on servers without a display
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model_o import SRIntegratedPLIP

# CLIP / PLIP normalization statistics (matches A.Normalize defaults)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TILE_SIZE = 224
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def load_model(checkpoint, num_classes, device):
    model = SRIntegratedPLIP(num_classes=num_classes)

    if str(checkpoint).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(checkpoint, device="cpu")
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for key in ("model_state_dict", "state_dict", "model"):
            if key in state:
                state = state[key]
                break

    # strip the prefix added by nn.DataParallel / DDP
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)  # strict: fails loudly on a mismatch

    return model.to(device).eval()  # eval() matters because of BatchNorm


def make_blend_window(size, min_weight=0.1):
    """2D Hann window so tile centers weigh more than tile borders (reduces seams)."""
    w1d = np.hanning(size)
    w1d = np.clip(w1d, min_weight, 1.0)
    return np.outer(w1d, w1d).astype(np.float32)


def find_peaks(heatmap, threshold, kernel=3, topk=200):
    """CenterNet-style NMS on one (H, W) map. Returns [(x, y, score), ...]."""
    h = heatmap[None, None]
    pooled = F.max_pool2d(h, kernel, stride=1, padding=kernel // 2)
    scores = (h * (pooled == h)).flatten()
    scores, idx = scores.topk(min(topk, scores.numel()))
    width = heatmap.shape[1]
    return [
        (i % width, i // width, s)
        for s, i in zip(scores.tolist(), idx.tolist())
        if s >= threshold
    ]


@torch.no_grad()
def predict_large_image(
    model,
    path,
    device,
    tile_size=TILE_SIZE,
    stride=112,
    batch_size=16,
    stitch_sr=True,
):
    """Run sliding-window inference and blend overlapping tiles back together."""
    original = np.array(Image.open(path).convert("RGB"))
    H, W = original.shape[:2]

    # Pad bottom/right edges so sliding window covers every pixel cleanly
    pad_h = (
        (stride - (H - tile_size) % stride) % stride
        if H > tile_size
        else max(0, tile_size - H)
    )
    pad_w = (
        (stride - (W - tile_size) % stride) % stride
        if W > tile_size
        else max(0, tile_size - W)
    )
    padded = np.pad(original, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    pH, pW = padded.shape[:2]

    mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(CLIP_STD).view(3, 1, 1)

    coords = [
        (y, x)
        for y in range(0, pH - tile_size + 1, stride)
        for x in range(0, pW - tile_size + 1, stride)
    ]

    hm_blend = make_blend_window(tile_size)
    heatmap_sum = None
    weight_map = np.zeros((pH, pW), dtype=np.float32)

    sr_sum = None
    sr_weight_map = None
    sr_blend = None
    sr_size = None
    sr_scale = None

    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i : i + batch_size]
        tiles = []
        for y, x in batch_coords:
            tile = padded[y : y + tile_size, x : x + tile_size]
            t = torch.from_numpy(tile).permute(2, 0, 1).float() / 255.0
            tiles.append((t - mean) / std)

        batch = torch.stack(tiles).to(device)
        hm_batch, sr_batch = model(batch)  # hm: (B, C, h, w), sr: (B, 3, srH, srW)

        # Upsample each tile heatmap to tile_size x tile_size before stitching
        hm_batch = (
            F.interpolate(
                hm_batch.float(),
                size=(tile_size, tile_size),
                mode="bilinear",
                align_corners=False,
            )
            .cpu()
            .numpy()
        )

        if heatmap_sum is None:
            num_classes = hm_batch.shape[1]
            heatmap_sum = np.zeros((num_classes, pH, pW), dtype=np.float32)

        for (y, x), hm in zip(batch_coords, hm_batch):
            heatmap_sum[:, y : y + tile_size, x : x + tile_size] += hm * hm_blend
            weight_map[y : y + tile_size, x : x + tile_size] += hm_blend

        if stitch_sr:
            sr_batch = sr_batch.float().cpu().numpy()
            if sr_sum is None:
                sr_ch, sr_h, sr_w = sr_batch.shape[1], sr_batch.shape[2], sr_batch.shape[3]
                sr_size = sr_h  # assumes square SR tile output
                sr_scale = sr_size / tile_size
                sr_pH = int(round(pH * sr_scale))
                sr_pW = int(round(pW * sr_scale))
                sr_sum = np.zeros((sr_ch, sr_pH, sr_pW), dtype=np.float32)
                sr_weight_map = np.zeros((sr_pH, sr_pW), dtype=np.float32)
                sr_blend = make_blend_window(sr_size)

            for (y, x), sr_tile in zip(batch_coords, sr_batch):
                sy = int(round(y * sr_scale))
                sx = int(round(x * sr_scale))
                sr_sum[:, sy : sy + sr_size, sx : sx + sr_size] += sr_tile * sr_blend
                sr_weight_map[sy : sy + sr_size, sx : sx + sr_size] += sr_blend

    stitched_hm = heatmap_sum / np.maximum(weight_map, 1e-8)
    stitched_hm = torch.from_numpy(stitched_hm[:, :H, :W])

    stitched_sr = None
    if stitch_sr and sr_sum is not None:
        sr_H = int(round(H * sr_scale))
        sr_W = int(round(W * sr_scale))
        stitched_sr = sr_sum / np.maximum(sr_weight_map, 1e-8)
        stitched_sr = stitched_sr[:, :sr_H, :sr_W]
        # Min-max rescale for display
        stitched_sr = (stitched_sr - stitched_sr.min()) / (
            stitched_sr.max() - stitched_sr.min() + 1e-8
        )
        stitched_sr = np.transpose(stitched_sr, (1, 2, 0))

    return original, stitched_hm, stitched_sr, len(coords)


def save_raw_overlay(original, heatmap_np, out_path, alpha=0.45):
    """Low-memory direct PNG overlay save for very large images."""
    cmap = plt.get_cmap("YlOrRd")
    colored = (cmap(np.clip(heatmap_np, 0.0, 1.0))[..., :3] * 255.0).astype(np.float32)
    blended = (1.0 - alpha) * original.astype(np.float32) + alpha * colored
    Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8)).save(out_path)


def save_raw_heatmap(heatmap_np, out_path, cmap_name="YlOrRd"):
  """Save just the colorized heatmap with a 0-1 colorbar on the side."""
  fig, ax = plt.subplots(figsize=(10, 6))
  im = ax.imshow(heatmap_np, cmap=cmap_name, vmin=0, vmax=1)
  ax.axis("off")

  cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
  cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
  cbar.set_label("Confidence", fontsize=11)

  fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.05)
  plt.close(fig)

def visualize(
    model,
    path,
    out_dir,
    device,
    tile_size,
    stride,
    batch_size,
    threshold,
    alpha,
    nms_kernel,
    topk,
    class_names,
    save_overlay_only=False,
    save_heatmap_only=False,
):
    original, heatmap, sr, num_tiles = predict_large_image(
        model=model,
        path=path,
        device=device,
        tile_size=tile_size,
        stride=stride,
        batch_size=batch_size,
        stitch_sr=not (save_overlay_only or save_heatmap_only),
    )
    num_classes, H, W = heatmap.shape

    if save_heatmap_only:
        for c in range(num_classes):
            name = class_names[c].replace(" ", "_")
            out_path = out_dir / f"{path.stem}_{name}_heatmap_only.png"
            save_raw_heatmap(heatmap[c].numpy(), out_path)
            print(f"{path.name} ({num_tiles} tiles): saved {out_path}")
        return

    if save_overlay_only:
        for c in range(num_classes):
            name = class_names[c].replace(" ", "_")
            out_path = out_dir / f"{path.stem}_{name}_overlay.png"
            save_raw_overlay(original, heatmap[c].numpy(), out_path, alpha=alpha)
            print(f"{path.name} ({num_tiles} tiles): saved {out_path}")
        return

    fig, axes = plt.subplots(
        num_classes, 4, figsize=(18, 4.5 * num_classes), squeeze=False
    )
    for c in range(num_classes):
        hm_c = heatmap[c]
        peaks = find_peaks(hm_c, threshold, kernel=nms_kernel, topk=topk)
        name = class_names[c]
        ax = axes[c]

        ax[0].imshow(original)
        ax[0].set_title(f"Input ({W}x{H}, {num_tiles} tiles)")

        # Fixed 0-1 scale so images are comparable
        im = ax[1].imshow(hm_c.numpy(), cmap="YlOrRd", vmin=0, vmax=1)
        ax[1].set_title(f"{name}: stitched, max={hm_c.max().item():.3f}")
        fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)

        ax[2].imshow(original)
        ax[2].imshow(hm_c.numpy(), cmap="YlOrRd", vmin=0, vmax=1, alpha=alpha)
        if peaks:
            xs = [px for px, _, _ in peaks]
            ys = [py for _, py, _ in peaks]
            ax[2].scatter(xs, ys, s=40, c="white", marker="x", linewidths=1.5)
        ax[2].set_title(f"Overlay, {len(peaks)} peaks >= {threshold}")

        ax[3].imshow(sr)
        ax[3].set_title("SR head output (stitched, rescaled)")

        for a in ax:
            a.axis("off")

    fig.tight_layout()
    out_path = out_dir / f"{path.stem}_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{path.name} ({num_tiles} tiles): saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default=r"D:\MTech Project\code\model\saved_models\h_o.safetensors",
    )
    p.add_argument(
        "--images",
        nargs="+",
        default=[r"D:\MTech Project\2_temp_white_corrected\image.jpg"],
        help="files or folders",
    )
    p.add_argument("--out-dir", default="heatmaps")
    p.add_argument("--num-classes", type=int, default=1)
    p.add_argument("--class-names", nargs="+")
    p.add_argument("--tile-size", type=int, default=TILE_SIZE)
    p.add_argument("--stride", type=int, default=112, help="step size between tiles")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.6)
    p.add_argument("--nms-kernel", type=int, default=15, help="NMS kernel size in pixels")
    p.add_argument("--topk", type=int, default=500, help="max peaks to keep per image")
    p.add_argument("--alpha", type=float, default=0.45)
    p.add_argument(
        "--save-overlay-only",
        action="store_true",
        help="save direct blended PNGs instead of Matplotlib figures (low memory)",
    )
    p.add_argument(
        "--save-heatmap-only",
        action="store_true",
        help="save only the stitched colorized heatmap PNG",
    )
    args = p.parse_args()

    names = args.class_names or [f"class {i}" for i in range(args.num_classes)]
    if len(names) != args.num_classes:
        p.error("--class-names must have one name per class")

    paths = []
    for item in map(Path, args.images):
        if item.is_dir():
            paths += sorted(f for f in item.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        else:
            paths.append(item)

    if not paths:
        print("No matching images found.")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, args.num_classes, device)

    for path in paths:
        visualize(
            model=model,
            path=path,
            out_dir=out_dir,
            device=device,
            tile_size=args.tile_size,
            stride=args.stride,
            batch_size=args.batch_size,
            threshold=args.threshold,
            alpha=args.alpha,
            nms_kernel=args.nms_kernel,
            topk=args.topk,
            class_names=names,
            save_overlay_only=args.save_overlay_only,
            save_heatmap_only=args.save_heatmap_only,
        )


if __name__ == "__main__":
    main()