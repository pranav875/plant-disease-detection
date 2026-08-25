"""
train.py
--------
Two-stage transfer-learning training loop with class-weight support.

Stage 1 — Feature Extraction  (backbone frozen, head only)
Stage 2 — Fine-Tuning         (top backbone layers unfrozen, tiny LR)

Run from the project root:
    python src/train.py
"""

import os
import sys
import json
import pathlib
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import build_dataset, get_dataset_sizes, CLASS_NAMES
from model import build_model, compile_model, prepare_for_finetuning

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
MODELS_DIR   = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH   = MODELS_DIR / "potato_disease_mobilenetv2.keras"
HISTORY_PATH = MODELS_DIR / "training_history.json"

# ── Hyperparameters ───────────────────────────────────────────────────────────
STAGE1_EPOCHS = 20
STAGE2_EPOCHS = 15
STAGE1_LR     = 1e-3
STAGE2_LR     = 1e-5
FINE_TUNE_AT  = 80    # unfreeze MobileNetV2 layers from this index onward
# ──────────────────────────────────────────────────────────────────────────────


def compute_class_weights(data_dir: pathlib.Path) -> dict:
    """
    Compute per-class weights to handle class imbalance.
    Classes with fewer images receive a higher weight so the model
    pays proportionally more attention to them.

    Formula: weight_i = total / (n_classes * count_i)
    """
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    counts = []
    for class_dir in class_dirs:
        n = sum(
            1 for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        counts.append(n)

    total     = sum(counts)
    n_classes = len(counts)
    weights   = {i: total / (n_classes * c) for i, c in enumerate(counts)}

    print("Class weights (imbalance correction):")
    for i, (d, c) in enumerate(zip(class_dirs, counts)):
        print(f"  {d.name:<14}: {c:4d} images  weight={weights[i]:.3f}")
    return weights


def build_callbacks(stage: int) -> list:
    """Keras callbacks for each training stage."""
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]
    if stage == 1:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1,
            )
        )
    return callbacks


def merge_histories(h1: dict, h2: dict) -> dict:
    merged = {}
    for key in h1:
        merged[key] = h1[key] + h2.get(key, [])
    return merged


def main():
    # ── 1. Dataset ────────────────────────────────────────────────────────────
    sizes = get_dataset_sizes(str(DATASET_ROOT))
    print("Dataset sizes:", sizes)

    if sizes.get("train", 0) == 0:
        print("\n[ERROR] No training images found. Run src/prepare_dataset.py first.")
        sys.exit(1)

    train_ds = build_dataset(DATASET_ROOT / "train",      augment=True,  shuffle=True)
    val_ds   = build_dataset(DATASET_ROOT / "validation", augment=False, shuffle=False)

    print(f"\nClass names: {CLASS_NAMES}")
    class_weights = compute_class_weights(DATASET_ROOT / "train")

    # ── 2. Build + compile model (Stage 1) ───────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 1: Feature Extraction (backbone frozen)")
    print("=" * 60)

    model, base_model = build_model()
    compile_model(model, learning_rate=STAGE1_LR)

    print(f"  Trainable params : {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")
    print(f"  Frozen params    : {sum(tf.size(w).numpy() for w in model.non_trainable_weights):,}\n")

    # ── 3. Stage 1 training ───────────────────────────────────────────────────
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        callbacks=build_callbacks(stage=1),
        class_weight=class_weights,
    )

    best_s1 = max(history1.history["val_accuracy"])
    print(f"\nStage 1 best val accuracy: {best_s1:.4f}")

    # ── 4. Stage 2 fine-tuning ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"STAGE 2: Fine-Tuning (unfreezing from layer {FINE_TUNE_AT})")
    print("=" * 60)

    prepare_for_finetuning(model, base_model,
                           unfreeze_from_layer=FINE_TUNE_AT,
                           learning_rate=STAGE2_LR)

    print(f"  Trainable params : {sum(tf.size(w).numpy() for w in model.trainable_weights):,}\n")

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=len(history1.history["accuracy"]),
        epochs=len(history1.history["accuracy"]) + STAGE2_EPOCHS,
        callbacks=build_callbacks(stage=2),
        class_weight=class_weights,
    )

    best_s2 = max(history2.history["val_accuracy"])
    print(f"\nStage 2 best val accuracy: {best_s2:.4f}")

    # ── 5. Save ───────────────────────────────────────────────────────────────
    model.save(str(MODEL_PATH))
    print(f"\n✓ Model saved: {MODEL_PATH}")

    full_history = merge_histories(history1.history, history2.history)
    with open(HISTORY_PATH, "w") as f:
        json.dump(full_history, f, indent=2)
    print(f"✓ Training history saved: {HISTORY_PATH}")

    print("\n─── Training complete ──────────────────────────────────────")
    print(f"  Evaluate : python src/evaluate.py")
    print(f"  Predict  : python src/predict.py --image <path>")


if __name__ == "__main__":
    main()
