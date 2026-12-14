# H. pylori Detection with PLIP

This project provides an end-to-end deep-learning pipeline for detecting H. pylori-associated bacteria in histopathology tissue images. It combines a PLIP/ViT detector with an optional ResNet18 patch classifier and includes tools for dataset preparation, training, sliding-window inference, heatmap visualization, and desktop viewing.

## Features

- **Sliding-window whole-slide inference** using 224 x 224 overlapping patches
- **CenterNet-style detection** with Gaussian heatmaps and non-maximum suppression
- **Optional H. pylori classifier** that filters candidate detections
- **Super-resolution head** integrated into the main detector
- **PyQt6 desktop application** for loading slides and adjusting confidence thresholds
- **Heatmap, overlay, and super-resolution visualization**
- **Balanced positive/negative patch dataset generation**
- **Progressive backbone unfreezing** during detector training

## How It Works

1. The tissue image is divided into overlapping 224 x 224 patches.
2. `SRIntegratedPLIP` uses the `vinid/plip` vision backbone with a ViT feature pyramid.
3. A detection head predicts a confidence heatmap, while an auxiliary head predicts a super-resolution image.
4. Peaks are extracted with NMS and mapped back to full-image coordinates.
5. Overlapping detections are merged using global distance-based NMS.
6. When a classifier checkpoint is supplied, 64 x 64 crops around each candidate are classified to retain likely H. pylori detections.

## Repository Structure

| File | Purpose |
| --- | --- |
| `app.py` | PyQt6 desktop application for loading and annotating tissue images |
| `pipeline_class.py` | End-to-end sliding-window inference and optional classification pipeline |
| `model.py` | PLIP-backed detector architecture and super-resolution head |
| `train.py` | Detector training, validation, mAP evaluation, and checkpoint saving |
| `augment.py` | Histopathology dataset loader with augmentation and Gaussian heatmap generation |
| `loss.py` | CenterNet focal and supporting loss functions |
| `slices.py` | Positive and negative 224 x 224 slice generation and dataset balancing |
| `heatmap_vis.py` | Tiled heatmap, overlay, and super-resolution visualization |
| `classifier.ipynb` | ResNet18 classifier data preparation and training workflow |

## Requirements

- Python 3.10 or later
- PyTorch with CUDA recommended for training and large-image inference
- Internet access on the first run to download the `vinid/plip` backbone

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision transformers safetensors opencv-python numpy scipy Pillow matplotlib tqdm albumentations PyQt6 pandas scikit-learn
```

The application uses:

- **Detector weights:** `./saved_models/h_o.safetensors`
- **Optional classifier weights:** selected interactively from the desktop app

The repository does not include trained weights. Place compatible detector and classifier checkpoints at the paths described below.

## Run the Desktop Application

```bash
mkdir -p saved_models
# Copy a compatible detector checkpoint to saved_models/h_o.safetensors
python app.py
```

In the application:

1. Load a tissue slide (`PNG`, `JPG`, `JPEG`, `TIF`, or `TIFF`).
2. Optionally load a `.pth` or `.pt` ResNet18 classifier checkpoint.
3. Run AI analysis.
4. Adjust detector and H. pylori confidence thresholds.
5. Toggle between the original and annotated image.

Running without a classifier performs detector-only inference.

## Run Inference from the Command Line

Edit the paths in the `__main__` block of `pipeline_class.py`, then run:

```bash
python pipeline_class.py
```

The default pipeline settings use:

- 224 x 224 patches
- 200-pixel sliding-window stride
- 10-pixel global NMS threshold
- 0.5 H. pylori classifier threshold
- 64 x 64 classifier crops

Annotated output is saved to `test_images/annotated_result.jpg` by default.

## Visualize Heatmaps

`heatmap_vis.py` runs tiled inference and creates stitched heatmaps and overlays.

```bash
python heatmap_vis.py \
  --checkpoint ./saved_models/h_o.safetensors \
  --images ./test_images/slide.tif \
  --stride 112 \
  --out-dir ./visualizations
```

See `python heatmap_vis.py --help` for available visualization and tiling options.

## Prepare a Balanced Detector Dataset

Update the input and output paths in `slices.py`, then run:

```bash
python slices.py
```

The script expects positive full images and YOLO-format labels:

```text
balanced_slices/
  images/
    pos_slide_x0_y0.jpg
    neg_slide_x224_y0.jpg
  labels/
    pos_slide_x0_y0.txt
```

Positive label files contain absolute coordinates in the generated slice:

```text
x_center y_center
```

The script creates tissue-only negative slices and balances negative samples against positive samples.

## Train the Detector

Prepare `./balanced_slices` with `images/` and `labels/`, then run:

```bash
python train.py
```

Training uses:

- A random 90/10 patch split
- Gaussian detection heatmaps
- CenterNet focal loss
- An auxiliary L1 super-resolution loss
- Progressive unfreezing of selected PLIP backbone layers
- Best-checkpoint selection by validation mAP

The best `.safetensors` checkpoint is saved to:

```text
./saved_models_unfreeze/hpylori_best_model.safetensors
```

## Train the Optional ResNet18 Classifier

The classifier workflow is provided in `classifier.ipynb`. It prepares positive and negative patches, keeps train/validation splits independent by source image, applies class balancing, and saves the best checkpoint as:

```text
checkpoints/best_classifier.pth
```

For the notebook, run it in Jupyter or Kaggle and update the dataset paths in the configuration cell.

## Output Format

The inference pipeline returns a list of detections. Detector-only results contain coordinates and detector confidence:

```json
[
  {
    "coord": [512, 384],
    "conf": 0.87
  }
]
```

Classifier-filtered results additionally include the H. pylori probability:

```json
[
  {
    "coord": [512, 384],
    "conf": 0.87,
    "hp_prob": 0.93
  }
]
```

## Notes

- This repository is an inference and training implementation; trained weights and original datasets are not stored here.
- Dataset paths in `train.py`, `slices.py`, and `classifier.ipynb` contain examples or environment-specific paths and may need updating.
- Confidence thresholds are user-tunable and are not a substitute for clinical validation.