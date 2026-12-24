# Face-Mash-Detection-System
"""Step 1: turn the Kaggle dataset into (a) YOLO format and (b) face crops.

Expected input (after you download and unzip from Kaggle):
    data/raw/images/*.png
    data/raw/annotations/*.xml
"""
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter

from PIL import Image

from config import CLASSES, CROP_DIR, RAW_DIR, YOLO_DIR

SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15   # the rest (15%) is the test set
CROP_PADDING = 0.10                 # add 10% around each face crop
MIN_CROP_SIDE = 12                  # skip tiny faces in the crop set


def parse_xml(path):
    """Return a list of (class_name, xmin, ymin, xmax, ymax)."""
    root = ET.parse(path).getroot()
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            continue
        bb = obj.find("bndbox")
        xmin, ymin, xmax, ymax = (int(float(bb.find(k).text))
                                  for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((name, xmin, ymin, xmax, ymax))
    return boxes


def find_image(img_dir, stem):
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
        p = img_dir / (stem + ext)
        if p.exists():
            return p
    return None


def main():
    img_dir = RAW_DIR / "images"
    ann_dir = RAW_DIR / "annotations"
    if not img_dir.exists() or not ann_dir.exists():
        sys.exit("Could not find data/raw/images and data/raw/annotations.\n"
                 "Download the dataset from Kaggle and unzip it into data/raw/ first.")

    # start clean so the script can be re-run
    for folder in (YOLO_DIR, CROP_DIR):
        if folder.exists():
            shutil.rmtree(folder)

    xmls = sorted(ann_dir.glob("*.xml"))
    random.Random(SEED).shuffle(xmls)
    n = len(xmls)
    n_train = int(TRAIN_FRAC * n)
    n_val = int(VAL_FRAC * n)
    splits = {
        "train": xmls[:n_train],
        "val": xmls[n_train:n_train + n_val],
        "test": xmls[n_train + n_val:],
    }

    counts = {s: Counter() for s in splits}
    images_per_split = Counter()

    for split, files in splits.items():
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        for xml_path in files:
            img_path = find_image(img_dir, xml_path.stem)
            if img_path is None:
                continue
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            lines = []
            for i, (name, x1, y1, x2, y2) in enumerate(parse_xml(xml_path)):
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                cls_id = CLASSES.index(name)
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                counts[split][name] += 1

                # face crop for the MobileNet classifier
                w, h = x2 - x1, y2 - y1
                if w >= MIN_CROP_SIDE and h >= MIN_CROP_SIDE:
                    box = (max(0, int(x1 - CROP_PADDING * w)),
                           max(0, int(y1 - CROP_PADDING * h)),
                           min(W, int(x2 + CROP_PADDING * w)),
                           min(H, int(y2 + CROP_PADDING * h)))
                    out_dir = CROP_DIR / split / name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    img.crop(box).save(out_dir / f"{xml_path.stem}_{i}.jpg", quality=95)

            shutil.copy(img_path, YOLO_DIR / "images" / split / img_path.name)
            (YOLO_DIR / "labels" / split / f"{xml_path.stem}.txt").write_text("\n".join(lines))
            images_per_split[split] += 1

    yaml_lines = [f"path: {YOLO_DIR.resolve().as_posix()}",
                  "train: images/train", "val: images/val", "test: images/test",
                  "names:"]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
    (YOLO_DIR / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    print("\nDone. Number of faces per class in each split:")
    print(f"{'split':<8}{'images':>8}" + "".join(f"{c:>24}" for c in CLASSES))
    for split in splits:
        row = f"{split:<8}{images_per_split[split]:>8}"
        row += "".join(f"{counts[split][c]:>24}" for c in CLASSES)
        print(row)
    print(f"\nYOLO data file: {(YOLO_DIR / 'data.yaml').as_posix()}")


if __name__ == "__main__":
    main()

