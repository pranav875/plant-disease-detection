"""
Build a minimal subset of the New Plant Diseases Dataset (Kaggle).

Usage:
    1. Download & extract the dataset from:
       https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset
    2. Set SOURCE_DIR below to the extracted folder that contains train/ and valid/.
    3. Run:  python make_minimal_dataset.py
"""

import os
import random
import shutil

# ---- CONFIG: edit these ----
SOURCE_DIR = "New Plant Diseases Dataset(Augmented)"   # folder with train/ and valid/
DEST_DIR = "minimal_plant_dataset"                      # output folder

CLASSES = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Apple___healthy",
]

TRAIN_IMAGES_PER_CLASS = 200
VALID_IMAGES_PER_CLASS = 50
SEED = 42
# -----------------------------

random.seed(SEED)


def copy_subset(split, n_per_class):
    src_split_dir = os.path.join(SOURCE_DIR, split)
    dst_split_dir = os.path.join(DEST_DIR, split)

    for class_name in CLASSES:
        src_class_dir = os.path.join(src_split_dir, class_name)
        dst_class_dir = os.path.join(dst_split_dir, class_name)

        if not os.path.isdir(src_class_dir):
            print(f"[WARN] Missing folder, skipping: {src_class_dir}")
            continue

        os.makedirs(dst_class_dir, exist_ok=True)

        all_images = [
            f for f in os.listdir(src_class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        random.shuffle(all_images)
        selected = all_images[:n_per_class]

        for fname in selected:
            shutil.copy2(
                os.path.join(src_class_dir, fname),
                os.path.join(dst_class_dir, fname),
            )

        print(f"[{split}] {class_name}: copied {len(selected)} images")


def main():
    print(f"Building minimal dataset in: {DEST_DIR}\n")
    copy_subset("train", TRAIN_IMAGES_PER_CLASS)
    copy_subset("valid", VALID_IMAGES_PER_CLASS)
    print("\nDone. Folder structure:")
    print(f"{DEST_DIR}/train/<class>/*.jpg")
    print(f"{DEST_DIR}/valid/<class>/*.jpg")


if __name__ == "__main__":
    main()