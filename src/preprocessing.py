"""
preprocessing.py
----------------
Centralises all image preprocessing and data-loading logic.

Key concepts implemented here
──────────────────────────────
1. MobileNetV2 preprocessing
   MobileNetV2 was trained with pixel values scaled to [-1, 1].
   tf.keras.applications.mobilenet_v2.preprocess_input() does exactly that:
       pixel = (pixel / 127.5) - 1

2. Data augmentation (training only)
   We apply small, realistic distortions so the model generalises better
   on a tiny 240-image training set.  Augmentation is turned OFF for
   validation and test loaders.

3. tf.data pipeline
   Using tf.data instead of ImageDataGenerator is the modern TF/Keras approach.
   It is faster (parallel prefetch), more flexible, and composable.
"""

import os
import pathlib
import tensorflow as tf

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE    = (224, 224)   # MobileNetV2 native input size
BATCH_SIZE  = 32
NUM_CLASSES = 3

# Reproducible class ordering (alphabetical matches tf.data's default sort)
CLASS_NAMES = ["Early_Blight", "Healthy", "Late_Blight"]
# ──────────────────────────────────────────────────────────────────────────────


# ─── Augmentation layer (applied to batches in the tf.data pipeline) ──────────
def build_augmentation_layer() -> tf.keras.Sequential:
    """
    Returns a Keras Sequential augmentation model that operates on BATCHES
    of shape (batch, 224, 224, 3).

    Moderate augmentation — strong enough to help generalisation on limited
    data, but not so aggressive that training images become unrecognisable.
    Vertical flips are excluded because leaves have a natural orientation.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.10),        # ±36°
            tf.keras.layers.RandomZoom(0.10),            # ±10% zoom
            tf.keras.layers.RandomTranslation(0.10, 0.10),
            tf.keras.layers.RandomBrightness(0.08),      # subtle brightness
            tf.keras.layers.RandomContrast(0.08),        # subtle contrast
        ],
        name="augmentation",
    )


# ─── tf.data loading helpers ──────────────────────────────────────────────────
def _decode_and_preprocess(file_path: tf.Tensor, label: tf.Tensor):
    """
    Decode a single JPEG/PNG, resize to 224×224, and apply MobileNetV2
    preprocessing (scale to [-1, 1]).
    """
    raw   = tf.io.read_file(file_path)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE)
    # MobileNetV2 expects float32 in [-1, 1]
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label


def build_dataset(
    data_dir: str,
    augment: bool = False,
    shuffle: bool = False,
    batch_size: int = BATCH_SIZE,
) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset from a folder of sub-folders (one per class).

    Args:
        data_dir  : path like "dataset/train"
        augment   : if True, augmentation is applied as a map step
        shuffle   : if True, shuffle with a fixed seed for reproducibility
        batch_size: images per batch

    Returns:
        Batched, prefetched tf.data.Dataset yielding (image, label) tuples
        where label is an integer (0=Early_Blight, 1=Healthy, 2=Late_Blight).
    """
    data_dir = pathlib.Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    # ── collect all image paths and their integer labels ──────────────────────
    file_paths, labels = [], []
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])

    if len(class_dirs) == 0:
        raise ValueError(f"No sub-folders found in {data_dir}. "
                         "Did you run prepare_dataset.py first?")

    actual_class_names = [d.name for d in class_dirs]
    # Warn if the discovered classes differ from what we expect
    if actual_class_names != CLASS_NAMES:
        print(f"[INFO] Discovered classes: {actual_class_names}")

    label_index = {name: i for i, name in enumerate(actual_class_names)}

    for class_dir in class_dirs:
        img_files = (
            list(class_dir.glob("*.jpg"))  + list(class_dir.glob("*.JPG"))  +
            list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.JPEG")) +
            list(class_dir.glob("*.png"))  + list(class_dir.glob("*.PNG"))
        )
        for img_path in img_files:
            file_paths.append(str(img_path))
            labels.append(label_index[class_dir.name])

    if len(file_paths) == 0:
        raise ValueError(f"No images found under {data_dir}. "
                         "Check that prepare_dataset.py ran successfully.")

    # ── build the dataset ─────────────────────────────────────────────────────
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(file_paths), seed=42)

    # Decode + preprocess (parallelised across CPU cores)
    ds = ds.map(_decode_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    # Batch first, then augment on whole batches (augmentation layer expects batch dim)
    ds = ds.batch(batch_size)

    # Augmentation: only for training data, applied to whole batches
    if augment:
        aug_layer = build_augmentation_layer()
        ds = ds.map(
            # Clip back to [-1, 1] after augmentation — RandomBrightness can
            # push values outside MobileNetV2's expected input range.
            lambda x, y: (tf.clip_by_value(aug_layer(x, training=True), -1.0, 1.0), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


def get_dataset_sizes(dataset_root: str) -> dict[str, int]:
    """Return the number of images in each split for quick sanity checks."""
    sizes = {}
    for split in ("train", "validation", "test"):
        split_dir = pathlib.Path(dataset_root) / split
        if split_dir.exists():
            count = sum(
                1 for p in split_dir.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            sizes[split] = count
    return sizes


# ── Quick sanity-check when run directly ─────────────────────────────────────
if __name__ == "__main__":
    ROOT = os.path.join(os.path.dirname(__file__), "..", "dataset")
    sizes = get_dataset_sizes(ROOT)
    print("Dataset sizes:", sizes)

    for split, aug in [("train", True), ("validation", False), ("test", False)]:
        ds = build_dataset(os.path.join(ROOT, split), augment=aug)
        for images, labels in ds.take(1):
            print(
                f"  {split:12s}  batch shape: {images.shape}  "
                f"labels: {labels.numpy()[:8]}  "
                f"pixel range: [{images.numpy().min():.2f}, {images.numpy().max():.2f}]"
            )
    print("\n✓ Preprocessing pipeline OK")
