import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from safetensors.torch import load_file
from scipy.spatial import cKDTree
import torch.nn.functional as F
import torchvision.models as models
import torch.nn as nn
from PIL import Image

# ==========================================
# NMS + COORDINATE EXTRACTION
# ==========================================
def extract_coordinates_nms(heatmaps, downsample_factor=8, conf_threshold=0.1, kernel_size=3):
    if heatmaps.max() > 1.0 or heatmaps.min() < 0.0:
        heatmaps = torch.sigmoid(heatmaps)
        
    pad = (kernel_size - 1) // 2
    hmax = F.max_pool2d(heatmaps, kernel_size=kernel_size, stride=1, padding=pad)
    peaks = (heatmaps == hmax).float() * heatmaps
    
    batch_coords = []
    for b in range(heatmaps.shape[0]):
        peak_map = peaks[b, 0]
        y_coords, x_coords = torch.where(peak_map > conf_threshold)
        scores = peak_map[y_coords, x_coords]
        coords = [{"x": int(x.item() * downsample_factor),
                   "y": int(y.item() * downsample_factor),
                   "conf": score.item()}
                  for y, x, score in zip(y_coords, x_coords, scores)]
        batch_coords.append(coords)
    return batch_coords


# ==========================================
# GLOBAL STITCHING
# ==========================================
def stitch_to_whole_slide(slice_predictions, distance_threshold=10.0):
    """Merges overlapping predictions using Global NMS and preserves confidence."""
    global_points, global_scores = [], []
    
    for slice_data in slice_predictions:
        off_x, off_y = slice_data['offset_x'], slice_data['offset_y']
        for pt, score in zip(slice_data['points'], slice_data['scores']):
            global_points.append([pt[0] + off_x, pt[1] + off_y])
            global_scores.append(score)
            
    if not global_points:
        return []

    global_points = np.array(global_points)
    global_scores = np.array(global_scores)
    
    sorted_indices = np.argsort(global_scores)[::-1]
    global_points  = global_points[sorted_indices]
    global_scores  = global_scores[sorted_indices]
    
    final_results = []
    active = np.ones(len(global_points), dtype=bool)
    tree   = cKDTree(global_points)
    
    for i in range(len(global_points)):
        if not active[i]:
            continue
        final_results.append({
            'coord': global_points[i].tolist(),
            'conf':  float(global_scores[i])
        })
        neighbors = tree.query_ball_point(global_points[i], distance_threshold)
        for n in neighbors:
            active[n] = False
            
    return final_results


# ==========================================
# H. PYLORI CLASSIFIER — ResNet18
# ==========================================
def build_classifier(freeze_backbone=False):
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone = nn.Sequential(*list(backbone.children())[:-1])
    if freeze_backbone:
        for param in backbone.parameters():
            param.requires_grad = False
    classifier = nn.Sequential(
        backbone,
        nn.Flatten(),
        nn.Linear(512, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(128, 1)
    )
    return classifier

def load_classifier(weights_path, device):
    """
    Loads the classifier using the exact same build_classifier() 
    function used during training — avoids any key mismatch.
    """
    model = build_classifier(freeze_backbone=False).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"[✓] Classifier loaded from {weights_path}")
    return model


# ==========================================
# CLASSIFY AND FILTER KEYPOINTS
# ==========================================
def classify_and_filter(final_global_coordinates, full_image_rgb,
                         classifier, device,
                         crop_size=64, hp_threshold=0.5,
                         batch_size=64):
    """
    For each detected keypoint:
      1. Crop a fixed window around it from the original image
      2. Run ResNet18 classifier
      3. Keep only H. pylori positive keypoints

    Args:
        final_global_coordinates: list of dicts {'coord': [x,y], 'conf': float}
                                  from stitch_to_whole_slide()
        full_image_rgb:           full slide as numpy [H, W, 3] in RGB
        classifier:               HPyloriClassifier in eval mode
        device:                   torch device
        crop_size:                patch size fed to classifier (must match training)
        hp_threshold:             sigmoid threshold for positive classification
        batch_size:               how many crops to classify at once

    Returns:
        list of dicts — same format as input but with 'hp_prob' added,
        containing only H. pylori positive keypoints
    """
    if not final_global_coordinates:
        return []

    img_h, img_w = full_image_rgb.shape[:2]
    half = crop_size // 2

    # Classifier-specific normalisation (ImageNet stats, same as training)
    clf_transform = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ---------- crop all patches ----------
    crops        = []   # transformed tensors
    valid_items  = []   # matching metadata

    for item in final_global_coordinates:
        gx, gy = int(item['coord'][0]), int(item['coord'][1])

        x1 = max(gx - half, 0);  x2 = min(gx + half, img_w)
        y1 = max(gy - half, 0);  y2 = min(gy + half, img_h)

        crop_np = full_image_rgb[y1:y2, x1:x2]   # numpy [h, w, 3]

        # Reflect-pad if the crop touches the image border
        pad_left  = half - (gx - x1)
        pad_right = half - (x2 - gx)
        pad_top   = half - (gy - y1)
        pad_bot   = half - (y2 - gy)

        if any([pad_left, pad_right, pad_top, pad_bot]):
            crop_np = np.pad(
                crop_np,
                ((pad_top, pad_bot), (pad_left, pad_right), (0, 0)),
                mode='reflect'
            )

        pil_crop = Image.fromarray(crop_np)
        crops.append(clf_transform(pil_crop))
        valid_items.append(item)

    # ---------- classify in batches ----------
    all_probs = []

    for start in range(0, len(crops), batch_size):
        batch = torch.stack(crops[start:start + batch_size]).to(device)
        with torch.no_grad():
            logits = classifier(batch)                      # [B, 1]
            probs  = torch.sigmoid(logits).squeeze(1)       # [B]
        all_probs.extend(probs.cpu().tolist())

    # ---------- filter ----------
    kept = []
    for item, prob in zip(valid_items, all_probs):
        if prob >= hp_threshold:
            kept.append({
                'coord':   item['coord'],
                'conf':    item['conf'],    # detector confidence
                'hp_prob': round(prob, 4)   # classifier probability
            })

    print(f"[✓] Classifier: {len(final_global_coordinates)} detections → "
          f"{len(kept)} confirmed H. pylori positive")
    return kept


# ==========================================
# FULL INFERENCE PIPELINE
# ==========================================
def run_inference_pipeline(image_path, model_weights_path, output_path,
                           classifier_weights_path=None,
                           patches_dir=None, device=None,
                           hp_threshold=0.5, clf_crop_size=64):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- Running on: {device.upper()} ---")
    print(f"--- Starting H. pylori Inference Pipeline ---")

    # ---- 1. Load detector ----
    print("Loading detector model...")
    import model_o
    model = model_o.SRIntegratedPLIP(num_classes=1)
    state_dict = load_file(model_weights_path)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    # ---- 2. Load classifier (optional — skipped if no weights given) ----
    classifier = None
    if classifier_weights_path is not None:
        classifier = load_classifier(classifier_weights_path, device)
    else:
        print("[!] No classifier weights provided — skipping classification step.")

    # ---- 3. Detector normalisation (PLIP stats) ----
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711])
    ])

    # ---- 4. Load image ----
    print(f"Loading image: {image_path}")
    full_image = cv2.imread(image_path)
    if full_image is None:
        raise ValueError("Could not read the image. Check the path!")

    draw_image     = full_image.copy()
    full_image_rgb = cv2.cvtColor(full_image, cv2.COLOR_BGR2RGB)
    img_h, img_w, _ = full_image_rgb.shape

    # ---- 5. Sliding window detection ----
    patch_size = 224
    stride     = 200
    batch_size = 64

    slice_predictions = []
    batch_tensors     = []
    batch_offsets     = []

    print(f"Slicing image ({img_w}x{img_h}) and running detector...")

    with torch.no_grad():
        for y in range(0, img_h - patch_size + 1, stride):
            for x in range(0, img_w - patch_size + 1, stride):
                patch        = full_image_rgb[y:y + patch_size, x:x + patch_size]
                patch_tensor = transform(patch)
                batch_tensors.append(patch_tensor)
                batch_offsets.append({'offset_x': x, 'offset_y': y})

                if len(batch_tensors) == batch_size:
                    inputs           = torch.stack(batch_tensors).to(device)
                    pred_heatmaps, _ = model(inputs)
                    pred_heatmaps    = torch.sigmoid(pred_heatmaps)

                    batch_results = extract_coordinates_nms(
                        pred_heatmaps, downsample_factor=8, conf_threshold=0.3
                    )
                    for i, result in enumerate(batch_results):
                        slice_predictions.append({
                            'offset_x': batch_offsets[i]['offset_x'],
                            'offset_y': batch_offsets[i]['offset_y'],
                            'points':   [[p['x'], p['y']] for p in result],
                            'scores':   [p['conf'] for p in result]
                        })
                    batch_tensors, batch_offsets = [], []

        # Leftover batch
        if batch_tensors:
            inputs           = torch.stack(batch_tensors).to(device)
            pred_heatmaps, _ = model(inputs)
            pred_heatmaps    = torch.sigmoid(pred_heatmaps)
            batch_results    = extract_coordinates_nms(
                pred_heatmaps, downsample_factor=8, conf_threshold=0.3
            )
            for i, result in enumerate(batch_results):
                slice_predictions.append({
                    'offset_x': batch_offsets[i]['offset_x'],
                    'offset_y': batch_offsets[i]['offset_y'],
                    'points':   [[p['x'], p['y']] for p in result],
                    'scores':   [p['conf'] for p in result]
                })

    # ---- 6. Stitch detections ----
    print("Stitching predictions back to whole slide...")
    final_global_coordinates = stitch_to_whole_slide(
        slice_predictions, distance_threshold=10.0
    )
    print(f"[✓] Detector found {len(final_global_coordinates)} candidate points.")

    # ---- 7. Classify and filter (if classifier loaded) ----
    if classifier is not None:
        final_global_coordinates = classify_and_filter(
            final_global_coordinates,
            full_image_rgb,
            classifier,
            device,
            crop_size=clf_crop_size,
            hp_threshold=hp_threshold,
            batch_size=batch_size
        )

    # ---- 8. Visualise ----
    print("Drawing confirmed H. pylori keypoints...")
    scale      = max(1, img_w // 800)
    center_dot = max(3, 3 * scale)

    for item in final_global_coordinates:
        gx, gy = int(item['coord'][0]), int(item['coord'][1])
        cv2.circle(draw_image, (gx, gy), center_dot, (0, 255, 0), -1)

    # ---- 9. Save patches (optional) ----
    if patches_dir is not None:
        os.makedirs(patches_dir, exist_ok=True)
        print("Saving individual patches...")
        half_size = 112
        for idx, item in enumerate(final_global_coordinates):
            gx, gy = int(item['coord'][0]), int(item['coord'][1])
            y1 = max(0, gy - half_size);  y2 = min(img_h, gy + half_size)
            x1 = max(0, gx - half_size);  x2 = min(img_w, gx + half_size)
            patch_crop = draw_image[y1:y2, x1:x2]
            cv2.imwrite(os.path.join(patches_dir, f"patch_{idx}.jpg"), patch_crop)

    # ---- 10. Save output image ----
    cv2.imwrite(output_path, draw_image)
    print(f"✅ Confirmed H. pylori: {len(final_global_coordinates)}")
    print(f"✅ Annotated image saved to: {output_path}")

    return final_global_coordinates


# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    RAW_IMAGE            = r""#add your image path here
    MODEL_WEIGHTS        = "./saved_models/h_o.safetensors"
    CLASSIFIER_WEIGHTS   = "./saved_models/best_classifier.pth"  # set None to skip
    OUTPUT_IMAGE         = "./test_images/annotated_result.jpg"
    PATCHES_DIR          = None               # set None to skip

    run_inference_pipeline(
        image_path               = RAW_IMAGE,
        model_weights_path       = MODEL_WEIGHTS,
        classifier_weights_path  = CLASSIFIER_WEIGHTS,
        output_path              = OUTPUT_IMAGE,
        patches_dir              = PATCHES_DIR,
        hp_threshold             = 0.5,    # tune after checking classifier output
        clf_crop_size            = 64      # must match what you trained with
    )