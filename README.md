# Face-Mask-Detection-System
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
"""Step 2: train YOLOv8 (main model) with transfer learning.

The first run downloads the pretrained weights (yolov8s.pt) automatically.
If your GPU runs out of memory, lower BATCH (try 8) or use "yolov8n.pt".
"""
from ultralytics import YOLO

from common import RUNS_DIR, YOLO_DIR, get_device

MODEL = "yolov8s.pt"   # small and accurate enough; "yolov8n.pt" is faster
EPOCHS = 50
IMG_SIZE = 640
BATCH = 16


def main():
    device = 0 if get_device().type == "cuda" else "cpu"
    print("Training on:", "GPU" if device == 0 else "CPU (this will be slow)")

    model = YOLO(MODEL)
    model.train(
        data=str((YOLO_DIR / "data.yaml").resolve()),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        patience=15,            # stop early if no improvement for 15 epochs
        device=device,
        project=str(RUNS_DIR),
        name="mask_yolov8s",
        exist_ok=True,
        seed=0,
        # augmentation (helps the small dataset)
        fliplr=0.5,
        hsv_v=0.4,              # brightness changes
        degrees=10,
        mosaic=1.0,
    )
    print("\nTraining finished. Best weights:",
          RUNS_DIR / "mask_yolov8s" / "weights" / "best.pt")


if __name__ == "__main__":
    main()
"""Step 3: train the baseline classifier (MobileNetV2) on face crops.

It looks at one cropped face and says: with mask / without mask / mask worn incorrectly.
"""
import copy
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from common import (CLASSES, IMG_SIZE, MEAN, MODELS_DIR, RESULTS_DIR, STD,
                    CropDataset, build_mobilenet, get_device)

EPOCHS = 15
BATCH = 32
LR = 1e-3
SEED = 0

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds += out.argmax(1).cpu().tolist()
            labels += y.cpu().tolist()
    preds, labels = np.array(preds), np.array(labels)
    return (total_loss / len(labels), float((preds == labels).mean()),
            float(f1_score(labels, preds, average="macro", zero_division=0)),
            labels, preds)


def plot_curves(history):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mobilenet_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right"); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("MobileNetV2 confusion matrix")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mobilenet_confusion_matrix.png", dpi=150)
    plt.close(fig)


def measure_speed(model, dataset, device, n=100):
    """Average time to classify ONE face crop (batch size 1)."""
    model.eval()
    n = min(n, len(dataset))
    xs = [dataset[i][0].unsqueeze(0).to(device) for i in range(n)]
    with torch.no_grad():
        for x in xs[:5]:                       # warm-up
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        for x in xs:
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - start) / n * 1000      # milliseconds


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    device = get_device()
    print("Training on:", device)

    train_ds = CropDataset("train", train_tf)
    val_ds = CropDataset("val", eval_tf)
    test_ds = CropDataset("test", eval_tf)
    print(f"Crops -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    if len(train_ds) == 0:
        raise SystemExit("No crops found. Run 01_prepare_data.py first.")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH, num_workers=2)

    # class weights: rare classes (mask worn incorrectly) get a bigger weight
    counts = np.bincount([label for _, label in train_ds.items], minlength=len(CLASSES))
    weights = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
    print("Training crops per class:", dict(zip(CLASSES, counts.tolist())))
    print("Class weights:", dict(zip(CLASSES, np.round(weights, 2).tolist())))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))

    model = build_mobilenet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_f1, best_state = -1.0, None
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc, va_f1, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        print(f"Epoch {epoch:02d}/{EPOCHS}  train acc {tr_acc:.3f}  "
              f"val acc {va_acc:.3f}  val F1 {va_f1:.3f}")
        if va_f1 > best_f1:
            best_f1, best_state = va_f1, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "classes": CLASSES}, MODELS_DIR / "mobilenet_best.pt")
    plot_curves(history)

    # ---- final test ----
    _, test_acc, test_f1, y_true, y_pred = run_epoch(model, test_loader, criterion, device)
    labels = list(range(len(CLASSES)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                   zero_division=0, output_dict=True)
    print("\n=== TEST RESULTS (MobileNetV2) ===")
    print(classification_report(y_true, y_pred, labels=labels, target_names=CLASSES, zero_division=0))
    plot_confusion(confusion_matrix(y_true, y_pred, labels=labels))

    ms = measure_speed(model, test_ds, device)
    print(f"Speed: {ms:.2f} ms per face crop  (~{1000 / ms:.0f} crops/second)")

    (RESULTS_DIR / "mobilenet_results.json").write_text(json.dumps({
        "test_accuracy": test_acc, "test_macro_f1": test_f1,
        "ms_per_crop": ms, "per_class": report,
    }, indent=2))
    print("Saved: models/mobilenet_best.pt and the plots in results/")


if __name__ == "__main__":
    main()
"""Step 4: test YOLOv8 on the test set and build the comparison table.

Usage:  python 04_evaluate.py
        python 04_evaluate.py --weights runs/mask_yolov8s/weights/best.pt
"""
import argparse
import json
import time

from ultralytics import YOLO

from common import CLASSES, RESULTS_DIR, RUNS_DIR, YOLO_DIR, get_device


def find_weights(arg):
    if arg:
        return arg
    candidates = sorted(RUNS_DIR.glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit("No best.pt found. Run 02_train_yolo.py first.")
    return str(candidates[-1])


def measure_fps(model, device, n=100):
    images = sorted((YOLO_DIR / "images" / "test").glob("*"))[:n]
    if not images:
        return 0.0
    for p in images[:3]:                       # warm-up
        model.predict(str(p), imgsz=640, device=device, verbose=False)
    start = time.time()
    for p in images:
        model.predict(str(p), imgsz=640, device=device, verbose=False)
    return len(images) / (time.time() - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    weights = find_weights(args.weights)
    print("Using weights:", weights)
    device = 0 if get_device().type == "cuda" else "cpu"
    model = YOLO(weights)

    metrics = model.val(data=str((YOLO_DIR / "data.yaml").resolve()), split="test",
                        imgsz=640, device=device, plots=True,
                        project=str(RUNS_DIR), name="test_eval", exist_ok=True)
    box = metrics.box
    per_class_ap50 = {metrics.names[int(c)]: float(box.ap50[j])
                      for j, c in enumerate(box.ap_class_index)}
    fps = measure_fps(model, device)

    yolo = {"precision": float(box.mp), "recall": float(box.mr),
            "mAP50": float(box.map50), "mAP50_95": float(box.map),
            "per_class_AP50": per_class_ap50, "fps": fps, "weights": weights}
    (RESULTS_DIR / "yolo_results.json").write_text(json.dumps(yolo, indent=2))

    print("\n=== TEST RESULTS (YOLOv8) ===")
    print(f"Precision: {yolo['precision']:.3f}   Recall: {yolo['recall']:.3f}")
    print(f"mAP@0.5: {yolo['mAP50']:.3f}   mAP@0.5:0.95: {yolo['mAP50_95']:.3f}")
    for name in CLASSES:
        if name in per_class_ap50:
            print(f"  AP@0.5 {name:<24}{per_class_ap50[name]:.3f}")
    print(f"Speed: {fps:.1f} images/second (whole image, all faces)")

    mob_file = RESULTS_DIR / "mobilenet_results.json"
    lines = ["| Model | What it does | Main result | Speed |", "|---|---|---|---|"]
    if mob_file.exists():
        mob = json.loads(mob_file.read_text())
        lines.append(f"| MobileNetV2 | Classifies one cropped face | "
                     f"Accuracy {mob['test_accuracy']:.3f}, macro F1 {mob['test_macro_f1']:.3f} | "
                     f"{mob['ms_per_crop']:.1f} ms per face |")
    lines.append(f"| YOLOv8s | Finds faces and classifies them | "
                 f"mAP@0.5 {yolo['mAP50']:.3f}, precision {yolo['precision']:.3f}, "
                 f"recall {yolo['recall']:.3f} | {fps:.1f} images/s |")
    table = "\n".join(lines)
    (RESULTS_DIR / "comparison_table.md").write_text(table + "\n")
    print("\nComparison table (also saved in results/comparison_table.md):\n")
    print(table)
    print("\nPlots (confusion matrix, PR curve) are in:", RUNS_DIR / "test_eval")


if __name__ == "__main__":
    main()
"""Step 5: live demo.

Webcam:   python 05_webcam_demo.py
Image:    python 05_webcam_demo.py --source my_photo.jpg
Video:    python 05_webcam_demo.py --source my_video.mp4
Press  q  to quit the webcam / video window.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import RESULTS_DIR, RUNS_DIR, get_device

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_weights(arg):
    if arg:
        return arg
    candidates = sorted(RUNS_DIR.glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit("No best.pt found. Run 02_train_yolo.py first.")
    return str(candidates[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    parser.add_argument("--source", default="0", help="0 = webcam, or a path to an image/video")
    parser.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    args = parser.parse_args()

    device = 0 if get_device().type == "cuda" else "cpu"
    model = YOLO(find_weights(args.weights))

    # ---- single image ----
    if Path(args.source).suffix.lower() in IMAGE_EXT:
        result = model.predict(args.source, conf=args.conf, device=device, verbose=False)[0]
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / "prediction.jpg"
        cv2.imwrite(str(out), result.plot())
        print("Saved:", out)
        return

    # ---- webcam or video ----
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Could not open the video source.")

    prev = time.time()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.predict(frame, conf=args.conf, device=device, verbose=False)[0]
        annotated = result.plot()

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))   # smoothed FPS
        prev = now
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Face Mask Detection (press q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
"""Step 6: Grad-CAM heatmaps for the MobileNetV2 classifier.

A heatmap shows WHERE in the face the model looked to make its decision.
Red/yellow = important area. We hope to see the nose and mouth region.
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from common import (CLASSES, IMG_SIZE, MEAN, MODELS_DIR, RESULTS_DIR, STD,
                    CropDataset, build_mobilenet, get_device)

SAMPLES_PER_CLASS = 4

tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class GradCAM:
    def __init__(self, model, layer):
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()
        output.register_hook(lambda grad: setattr(self, "gradients", grad.detach()))

    def __call__(self, model, x, class_idx=None):
        model.zero_grad()
        logits = model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))[0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), class_idx, F.softmax(logits, 1)[0].detach().cpu().numpy()


def overlay(image, cam):
    cam = cv2.resize(cam, image.size)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(0.55 * np.array(image) + 0.45 * heat)


def main():
    device = get_device()
    ckpt_path = MODELS_DIR / "mobilenet_best.pt"
    if not ckpt_path.exists():
        raise SystemExit("models/mobilenet_best.pt not found. Run 03_train_mobilenet.py first.")
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_mobilenet(pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    cam_tool = GradCAM(model, model.features[-1])

    dataset = CropDataset("test")
    rows = []
    for idx, name in enumerate(CLASSES):
        items = [p for p, label in dataset.items if label == idx][:SAMPLES_PER_CLASS]
        rows.append((name, items))

    RESULTS_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES), SAMPLES_PER_CLASS * 2,
                             figsize=(2.2 * SAMPLES_PER_CLASS * 2, 2.4 * len(CLASSES)))
    for r, (name, items) in enumerate(rows):
        for c in range(SAMPLES_PER_CLASS):
            ax_img, ax_cam = axes[r, 2 * c], axes[r, 2 * c + 1]
            ax_img.axis("off"); ax_cam.axis("off")
            if c >= len(items):
                continue
            image = Image.open(items[c]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            x = tf(image).unsqueeze(0).to(device)
            cam, pred, probs = cam_tool(model, x)
            ax_img.imshow(image)
            ax_img.set_title(f"true: {name}", fontsize=6)
            ax_cam.imshow(overlay(image, cam))
            ax_cam.set_title(f"pred: {CLASSES[pred]} ({probs[pred]:.2f})", fontsize=6)
    fig.tight_layout()
    out = RESULTS_DIR / "gradcam.png"
    fig.savefig(out, dpi=170)
    print("Saved:", out)


if __name__ == "__main__":
    main()
"""Helper code (model + dataset) used by the training scripts."""
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models

from config import *  # noqa: F401,F403
from config import CLASSES, CROP_DIR


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_mobilenet(num_classes=len(CLASSES), pretrained=True):
    """MobileNetV2 with a new final layer (transfer learning)."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


class CropDataset(Dataset):
    """Reads face crops from data/crops/<split>/<class_name>/*.jpg."""

    def __init__(self, split, transform=None):
        self.transform = transform
        self.items = []
        for idx, name in enumerate(CLASSES):
            folder = CROP_DIR / split / name
            for path in sorted(folder.glob("*.jpg")):
                self.items.append((path, idx))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
"""Settings shared by all scripts (no heavy imports here)."""
from pathlib import Path

# The three classes of the Kaggle "Face Mask Detection" dataset.
CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]

RAW_DIR = Path("data/raw")        # downloaded Kaggle files go here
YOLO_DIR = Path("data/yolo")      # created by 01_prepare_data.py
CROP_DIR = Path("data/crops")     # face crops for the MobileNet classifier
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
RUNS_DIR = Path("runs").resolve()

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
# Face Mask Detection (YOLOv8 + MobileNetV2)

Detects faces in an image or webcam video and labels each one:
**with_mask**, **without_mask**, or **mask_weared_incorrect**.

Two models are trained and compared:

| Model | Job |
|---|---|
| MobileNetV2 (baseline) | Classifies one cropped face |
| YOLOv8s (main model) | Finds faces AND classifies them in one step |

## Folder layout

```
face_mask_project/
  common.py              shared settings
  01_prepare_data.py     dataset -> YOLO format + face crops
  02_train_yolo.py       train YOLOv8
  03_train_mobilenet.py  train MobileNetV2 baseline
  04_evaluate.py         test YOLOv8, build comparison table
  05_webcam_demo.py      live demo (webcam / image / video)
  06_gradcam.py          heatmaps (explainability)
  requirements.txt
  data/raw/              <- you put the Kaggle dataset here
```

## Step 1: Install the software (one time)

1. **Python 3.10 or 3.11** from python.org. On Windows tick "Add Python to PATH".
2. **VS Code** from code.visualstudio.com, then install the **Python** extension inside VS Code.
3. **NVIDIA driver** (latest) if you have an NVIDIA GPU. Check with `nvidia-smi` in a terminal.
4. A free **Kaggle account** to download the dataset.

## Step 2: Download the dataset

Link: https://www.kaggle.com/datasets/andrewmvd/face-mask-detection

Click **Download** and unzip. Copy the two folders so you have:

```
face_mask_project/data/raw/images/        (853 .png files)
face_mask_project/data/raw/annotations/   (853 .xml files)
```

## Step 3: Create the environment

Open the `face_mask_project` folder in VS Code (File > Open Folder), open a terminal (Terminal > New Terminal) and run:

```
python -m venv venv
venv\Scripts\activate          (Windows)
source venv/bin/activate       (Mac / Linux)
```

Install PyTorch. Go to **https://pytorch.org/get-started/locally/**, choose your system, pip, and your CUDA version, then copy the command it shows. It looks like:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

(No GPU? Use the CPU command from the same page. Training will be slow.)

Then install the rest:

```
pip install -r requirements.txt
```

Check the GPU works:

```
python -c "import torch; print(torch.cuda.is_available())"
```

It should print `True`.

## Step 4: Run the project

Run these in order, from inside the `face_mask_project` folder:

```
python 01_prepare_data.py
python 02_train_yolo.py
python 03_train_mobilenet.py
python 04_evaluate.py
python 06_gradcam.py
python 05_webcam_demo.py
```

| Script | What you get | Time (GPU) |
|---|---|---|
| 01 | Prints the number of faces per class and split | 1 minute |
| 02 | `runs/mask_yolov8s/weights/best.pt` | 10 to 30 minutes |
| 03 | `models/mobilenet_best.pt`, curves, confusion matrix | 3 to 10 minutes |
| 04 | mAP, precision, recall, FPS, comparison table | 1 minute |
| 06 | `results/gradcam.png` | seconds |
| 05 | Live webcam window (press `q` to quit) | |

## Step 5: What goes in your report

- **Dataset table** from step 01 (faces per class).
- **Training curves**: `results/mobilenet_curves.png` and `runs/mask_yolov8s/results.png`.
- **Confusion matrices**: `results/mobilenet_confusion_matrix.png` and the one in `runs/test_eval/`.
- **Comparison table**: `results/comparison_table.md`.
- **Grad-CAM**: `results/gradcam.png`. Explain whether the model looks at the nose and mouth.
- **Webcam screenshots** from step 05, including hard cases (low light, side face, glasses).
- Compare your numbers with the earlier work listed in your proposal.

## Common problems

| Problem | Fix |
|---|---|
| `Could not find data/raw/images` | Put the Kaggle folders in `data/raw/` exactly as shown in Step 2 |
| CUDA out of memory | In `02_train_yolo.py` set `BATCH = 8` or `MODEL = "yolov8n.pt"` |
| Webcam does not open | Close Zoom/Teams/Camera app. Try `--source 1` |
| `torch.cuda.is_available()` is False | Reinstall PyTorch using the CUDA command from pytorch.org and update the NVIDIA driver |
| No GPU at all | Use Google Colab (free GPU): upload the project folder to Google Drive, set Runtime > T4 GPU, and run the scripts with `!python 02_train_yolo.py` |

## Notes

- The dataset is small (853 images) and has very few "mask_weared_incorrect" faces, so that class will have the lowest score. This is expected and should be discussed in your report.
- MobileNetV2 only classifies a face that is already cropped, so its accuracy is not directly the same thing as YOLOv8's mAP. In the report, compare them on quality and speed, and explain this difference.
- Use `--source` in the demo to test any image or video: `python 05_webcam_demo.py --source photo.jpg`
# Install PyTorch FIRST (see README, Step 3), then run:  pip install -r requirements.txt
ultralytics
opencv-python
scikit-learn
matplotlib
numpy
pillow
