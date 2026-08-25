"""
evaluate.py
-----------
Evaluates the trained model on the held-out test set and generates:

  1. Classification report  (accuracy, precision, recall, F1 per class)
  2. Confusion matrix        (saved as PNG + displayed)
  3. Training curves         (accuracy and loss vs epoch, saved as PNG)

Run from the project root:
    python src/evaluate.py
"""

import os
import sys
import json
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # Use non-interactive backend so plots save even without a display

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import build_dataset, CLASS_NAMES

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
MODELS_DIR   = PROJECT_ROOT / "models"
MODEL_PATH   = MODELS_DIR / "potato_disease_mobilenetv2.keras"
HISTORY_PATH = MODELS_DIR / "training_history.json"
# ──────────────────────────────────────────────────────────────────────────────


def load_model():
    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        print("  Run `python src/train.py` first.")
        sys.exit(1)
    print(f"Loading model from {MODEL_PATH} ...")
    return tf.keras.models.load_model(str(MODEL_PATH))


def collect_true_labels(data_dir: pathlib.Path) -> list[int]:
    """
    Walk the test directory and return labels in the same order that
    build_dataset() will yield them (alphabetical class order, all images
    in each class folder in sorted order).
    """
    labels = []
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    for idx, class_dir in enumerate(class_dirs):
        imgs = sorted(
            p for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        labels.extend([idx] * len(imgs))
    return labels


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(
        ax=ax,
        colorbar=True,
        cmap="Blues",
        values_format="d",
    )
    ax.set_title("Confusion Matrix — Test Set", fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_training_curves(history: dict, save_path: pathlib.Path):
    epochs = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Accuracy ──────────────────────────────────────────────────────────────
    axes[0].plot(epochs, history["accuracy"],     label="Train", linewidth=2)
    axes[0].plot(epochs, history["val_accuracy"], label="Val",   linewidth=2, linestyle="--")
    axes[0].set_title("Accuracy", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # ── Loss ──────────────────────────────────────────────────────────────────
    axes[1].plot(epochs, history["loss"],     label="Train", linewidth=2)
    axes[1].plot(epochs, history["val_loss"], label="Val",   linewidth=2, linestyle="--")
    axes[1].set_title("Loss", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("Training Curves — MobileNetV2 Plant Disease", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    model = load_model()

    # ── Collect test data ─────────────────────────────────────────────────────
    test_dir = DATASET_ROOT / "test"
    if not test_dir.exists():
        print(f"[ERROR] Test directory not found: {test_dir}")
        sys.exit(1)

    print("\nRunning inference on test set ...")
    test_ds   = build_dataset(test_dir, augment=False, shuffle=False, batch_size=32)
    y_true    = collect_true_labels(test_dir)

    # Get predictions
    probs  = model.predict(test_ds, verbose=1)   # shape: (N, 3)
    y_pred = np.argmax(probs, axis=1)

    # Discover actual class names from the folder structure
    class_dirs  = sorted([d for d in test_dir.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]

    # ── Classification report ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Classification Report — Test Set")
    print("=" * 60)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    # ── Save confusion matrix ─────────────────────────────────────────────────
    print("\nGenerating plots ...")
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        save_path=MODELS_DIR / "confusion_matrix.png",
    )

    # ── Training curves ───────────────────────────────────────────────────────
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH) as f:
            history = json.load(f)
        plot_training_curves(history, save_path=MODELS_DIR / "training_curves.png")
    else:
        print(f"  [SKIP] Training history not found at {HISTORY_PATH}")

    print("\n✓ Evaluation complete.")
    print(f"  Plots saved in {MODELS_DIR}")


if __name__ == "__main__":
    main()
