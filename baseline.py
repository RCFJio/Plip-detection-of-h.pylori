"""
Tile a single-class YOLO dataset (positive + negative images) and train YOLO26.

Expected input folder:
    root/
      positive/   images + YOLO txt labels
                  (labels next to the images, or in positive/labels/, or in a
                   parallel images/ -> labels/ layout)
      negative/   images only (no objects)

Pipeline:
    1. split source images 90:10 (train:val), separately for positive and
       negative images, so tiles of one photo never leak across the split
    2. slice every positive image into tiles with 20% overlap and keep tiles
       that contain at least one object
    3. slice negative images the same way and randomly sample empty tiles so
       that  positive_tiles : negative_tiles = --ratio  (e.g. 1:1, 1:2)
    4. write data.yaml and train YOLO26

Usage:
    pip install ultralytics
    python tile_and_train_yolo26.py --root dataset --ratio 1:2 --epochs 100
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PAD_VALUE = 114  # same grey Ultralytics uses for letterboxing


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def find_label(img, pos_dir):
    """Locate the YOLO txt label for a positive image."""
    candidates = [
        img.with_suffix(".txt"),
        pos_dir / "labels" / f"{img.stem}.txt",
    ]
    parts = list(img.parts)
    if "images" in parts:  # .../images/x.jpg -> .../labels/x.txt
        i = len(parts) - 1 - parts[::-1].index("images")
        candidates.append(Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))
    for c in candidates:
        if c.exists():
            return c
    return None


def read_labels(path, img_w, img_h):
    """Returns list of (cls, x1, y1, x2, y2) in pixels. Polygons -> bounding box."""
    boxes = []
    if path is None:
        return boxes
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        cls = 0  # single-class detection: every object becomes class 0
        vals = list(map(float, v[1:]))
        if len(vals) == 4:  # cx cy w h
            cx, cy, w, h = vals
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:  # segmentation polygon
            xs, ys = vals[0::2], vals[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        boxes.append((cls, x1 * img_w, y1 * img_h, x2 * img_w, y2 * img_h))
    return boxes


def tile_starts(length, tile, stride):
    """Start offsets covering [0, length) with the last tile flush to the edge."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def tile_origins(w, h, tile, overlap):
    stride = max(1, int(tile * (1 - overlap)))
    return [(x, y) for y in tile_starts(h, tile, stride) for x in tile_starts(w, tile, stride)]


def crop_tile(img, x0, y0, tile):
    crop = img[y0:y0 + tile, x0:x0 + tile]
    if crop.shape[0] != tile or crop.shape[1] != tile:  # image smaller than a tile
        canvas = np.full((tile, tile, 3), PAD_VALUE, dtype=np.uint8)
        canvas[:crop.shape[0], :crop.shape[1]] = crop
        crop = canvas
    return crop


def boxes_in_tile(boxes, x0, y0, tile, min_visible, min_px):
    """Clip boxes to the tile; drop boxes that are mostly cut off."""
    out = []
    for cls, bx1, by1, bx2, by2 in boxes:
        ix1, iy1 = max(bx1, x0), max(by1, y0)
        ix2, iy2 = min(bx2, x0 + tile), min(by2, y0 + tile)
        iw, ih = ix2 - ix1, iy2 - iy1
        area = max((bx2 - bx1) * (by2 - by1), 1e-9)
        if iw < min_px or ih < min_px or (iw * ih) / area < min_visible:
            continue
        cx = ((ix1 + ix2) / 2 - x0) / tile
        cy = ((iy1 + iy2) / 2 - y0) / tile
        out.append((cls, cx, cy, iw / tile, ih / tile))
    return out


def save_tile(tile_img, labels, out_root, split, name):
    img_path = out_root / "images" / split / f"{name}.jpg"
    lbl_path = out_root / "labels" / split / f"{name}.txt"
    cv2.imwrite(str(img_path), tile_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lbl_path.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels))


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------
def make_positive_tiles(images, pos_dir, split, out_root, args):
    n = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  ! cannot read {img_path}, skipped")
            continue
        h, w = img.shape[:2]
        boxes = read_labels(find_label(img_path, pos_dir), w, h)
        if not boxes:
            print(f"  ! no labels for {img_path.name}, skipped")
            continue
        for x0, y0 in tile_origins(w, h, args.tile, args.overlap):
            labels = boxes_in_tile(boxes, x0, y0, args.tile, args.min_visible, args.min_box_px)
            if not labels:
                continue  # tile without a (sufficiently visible) object is not positive
            save_tile(crop_tile(img, x0, y0, args.tile), labels, out_root, split,
                      f"pos_{img_path.stem}_{x0}_{y0}")
            n += 1
    return n


def make_negative_tiles(images, n_wanted, split, out_root, args, rng):
    # enumerate candidates first (only reads image headers), then sample
    candidates = []
    for img_path in images:
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            print(f"  ! cannot read {img_path}, skipped")
            continue
        candidates += [(img_path, x0, y0) for x0, y0 in tile_origins(w, h, args.tile, args.overlap)]

    if n_wanted > len(candidates):
        print(f"  ! only {len(candidates)} negative tiles available for '{split}', "
              f"wanted {n_wanted}; using all of them")
        n_wanted = len(candidates)
    chosen = rng.sample(candidates, n_wanted)

    by_image = {}
    for img_path, x0, y0 in chosen:
        by_image.setdefault(img_path, []).append((x0, y0))
    for img_path, origins in by_image.items():
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for x0, y0 in origins:
            save_tile(crop_tile(img, x0, y0, args.tile), [], out_root, split,
                      f"neg_{img_path.stem}_{x0}_{y0}")
    return n_wanted


def split_list(items, val_frac, rng):
    items = items[:]
    rng.shuffle(items)
    n_val = int(round(len(items) * val_frac))
    if len(items) > 1:
        n_val = min(max(n_val, 1), len(items) - 1)  # both splits non-empty
    return items[n_val:], items[:n_val]  # train, val


def parse_ratio(text):
    pos, neg = text.split(":")
    return float(pos), float(neg)


def preprocess(args):
    root = Path(args.root).resolve()
    pos_dir, neg_dir = root / "positive", root / "negative"
    out_root = Path(args.out).resolve()
    rng = random.Random(args.seed)

    pos_images = [p for p in list_images(pos_dir)]
    neg_images = list_images(neg_dir)
    if not pos_images or not neg_images:
        raise SystemExit(f"Need images in {pos_dir} and {neg_dir}")

    if out_root.exists():
        shutil.rmtree(out_root)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (out_root / kind / split).mkdir(parents=True, exist_ok=True)

    pos_ratio, neg_ratio = parse_ratio(args.ratio)
    pos_split = dict(zip(("train", "val"), split_list(pos_images, args.val_split, rng)))
    neg_split = dict(zip(("train", "val"), split_list(neg_images, args.val_split, rng)))

    for split in ("train", "val"):
        n_pos = make_positive_tiles(pos_split[split], pos_dir, split, out_root, args)
        n_neg = make_negative_tiles(neg_split[split], round(n_pos * neg_ratio / pos_ratio),
                                    split, out_root, args, rng)
        print(f"[{split}] source images: {len(pos_split[split])} pos / {len(neg_split[split])} neg"
              f"  ->  tiles: {n_pos} positive, {n_neg} negative")

    names = [args.class_name]  # single class
    yaml_path = out_root / "data.yaml"
    lines = [f"path: {out_root}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    yaml_path.write_text("\n".join(lines) + "\n")
    print(f"dataset written to {out_root}\n")
    return yaml_path


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train(yaml_path, args):
    from ultralytics import YOLO  # imported late so preprocessing works without it

    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.tile,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.run_name,
        seed=args.seed,
    )
    model.val()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder with positive/ and negative/")
    p.add_argument("--out", default="dataset_tiled")
    p.add_argument("--ratio", default="1:1", help="positive:negative tiles, e.g. 1:1 or 1:2")
    p.add_argument("--tile", type=int, default=640, help="tile size in px (also training imgsz)")
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--min-visible", type=float, default=0.4,
                   help="min fraction of a box that must be inside a tile to keep its label")
    p.add_argument("--min-box-px", type=float, default=4)
    p.add_argument("--class-name", default="object", help="name of the single class")
    p.add_argument("--model", default="yolo26n.pt", help="yolo26n/s/m/l/x.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="0, 0,1, cpu, mps ...")
    p.add_argument("--project", default="runs_yolo26")
    p.add_argument("--run-name", default="tiled")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-train", action="store_true", help="only build the dataset")
    args = p.parse_args()

    yaml_path = preprocess(args)
    if not args.no_train:
        train(yaml_path, args)


if __name__ == "__main__":
    main()
