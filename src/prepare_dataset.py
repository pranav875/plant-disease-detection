"""
prepare_dataset.py
------------------
Builds a balanced 300-image subset from the raw Kaggle download and splits it
into train / validation / test following an 80/10/10 ratio.

Expected raw Kaggle layout (two common variants are handled):
  Variant A — flat folders:
    <SOURCE_DIR>/Potato___healthy/
    <SOURCE_DIR>/Potato___Early_blight/
    <SOURCE_DIR>/Potato___Late_blight/

  Variant B — train+val split already exists:
    <SOURCE_DIR>/train/Potato___healthy/
    <SOURCE_DIR>/train/Potato___Early_blight/
    ...

Output layout:
  dataset/
    train/      Healthy/  Early_Blight/  Late_Blight/
    validation/ Healthy/  Early_Blight/  Late_Blight/
    test/       Healthy/  Early_Blight/  Late_Blight/

Per-class counts:
  Total  : 100  (balanced)
  Train  :  80  (80 %)
  Val    :  10  (10 %)
  Test   :  10  (10 %)
"""

import os
import random
import shutil

# ── CONFIG ────────────────────────────────────────────────────────────────────
# Point SOURCE_DIR to the folder containing the three class sub-folders.
SOURCE_DIR = os.path.expanduser("~/Downloads/dataset")
DEST_DIR   = os.path.join(os.path.dirname(__file__), "..", "dataset")

# Mapping: destination class name → possible source folder name(s)
# The script will try each name until it finds images.
CLASS_MAP = {
    "Healthy":      ["Potato___healthy",     "Healthy",     "healthy"],
    "Early_Blight": ["Potato___Early_blight","Early_Blight","Early blight"],
    "Late_Blight":  ["Potato___Late_blight", "Late_Blight", "Late blight"],
}

IMAGES_PER_CLASS = None  # None = use ALL available images per class
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10
SEED     = 42
# ──────────────────────────────────────────────────────────────────────────────

random.seed(SEED)

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def find_class_dir(base_dir: str, candidates: list[str]) -> str | None:
    """Return the first existing directory that matches one of the candidate names."""
    for name in candidates:
        path = os.path.join(base_dir, name)
        if os.path.isdir(path):
            return path
    return None


def collect_images(class_dir: str) -> list[str]:
    """Return full paths of all image files inside class_dir (non-recursive)."""
    imgs = []
    for fname in os.listdir(class_dir):
        if os.path.splitext(fname)[1].lower() in IMG_EXTENSIONS:
            imgs.append(os.path.join(class_dir, fname))
    return imgs


def copy_images(images: list[str], dest_dir: str) -> None:
    os.makedirs(dest_dir, exist_ok=True)
    for src_path in images:
        fname = os.path.basename(src_path)
        shutil.copy2(src_path, os.path.join(dest_dir, fname))


def get_search_roots(source_dir: str) -> list[str]:
    """
    Return candidate directories to look in.
    Handles both flat layout and train/valid sub-folders.
    """
    roots = [source_dir]
    for sub in ("train", "Train", "training", "valid", "Valid"):
        path = os.path.join(source_dir, sub)
        if os.path.isdir(path):
            roots.append(path)
    return roots


def main():
    if not os.path.isdir(SOURCE_DIR):
        print(
            f"\n[ERROR] Source directory not found: {SOURCE_DIR}\n"
            "  1. Download the dataset from Kaggle.\n"
            "  2. Extract it so that the class folders are somewhere inside it.\n"
            "  3. Update SOURCE_DIR in this script to point at the extracted folder.\n"
        )
        return

    search_roots = get_search_roots(SOURCE_DIR)
    print(f"Looking for class folders in: {search_roots}\n")

    for dest_class, candidates in CLASS_MAP.items():
        # ── find the source folder ────────────────────────────────────────────
        src_class_dir = None
        for root in search_roots:
            src_class_dir = find_class_dir(root, candidates)
            if src_class_dir:
                break

        if src_class_dir is None:
            print(f"[WARN] Could not find a source folder for '{dest_class}'. Tried: {candidates}")
            continue

        # ── collect & shuffle images ──────────────────────────────────────────
        all_images = collect_images(src_class_dir)
        random.shuffle(all_images)

        # Use all images when IMAGES_PER_CLASS is None
        if IMAGES_PER_CLASS is not None:
            all_images = all_images[:IMAGES_PER_CLASS]

        n = len(all_images)
        train_n = int(n * TRAIN_RATIO)
        val_n   = int(n * VAL_RATIO)
        # test gets the remainder to ensure no images are lost
        test_n  = n - train_n - val_n

        # ── split ─────────────────────────────────────────────────────────────
        train_imgs = all_images[:train_n]
        val_imgs   = all_images[train_n : train_n + val_n]
        test_imgs  = all_images[train_n + val_n :]

        # ── copy to destination ───────────────────────────────────────────────
        copy_images(train_imgs, os.path.join(DEST_DIR, "train",      dest_class))
        copy_images(val_imgs,   os.path.join(DEST_DIR, "validation", dest_class))
        copy_images(test_imgs,  os.path.join(DEST_DIR, "test",       dest_class))

        print(
            f"  {dest_class:<14}  total={n}  "
            f"train={len(train_imgs)}  val={len(val_imgs)}  test={len(test_imgs)}"
        )

    # ── summary ───────────────────────────────────────────────────────────────
    print("\n✓ Dataset prepared successfully.")
    print(f"  Output: {os.path.abspath(DEST_DIR)}")


if __name__ == "__main__":
    main()
