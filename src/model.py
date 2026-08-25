"""
model.py
--------
Builds the MobileNetV2-based transfer-learning model.

Architecture overview
──────────────────────
Input (224×224×3)
  └─ MobileNetV2 backbone  (pretrained on ImageNet, 2.2 M params)
       └─ GlobalAveragePooling2D      (flattens feature maps → 1280-D vector)
            └─ Dropout(0.3)           (regularisation — reduces overfitting)
                 └─ Dense(128, ReLU)  (learns task-specific combinations)
                      └─ Dropout(0.2)
                           └─ Dense(3, Softmax)  → [P(Early_Blight), P(Healthy), P(Late_Blight)]

Why MobileNetV2?
──────────────────
- Designed for resource-constrained settings (mobile / edge devices).
- Inverted residual blocks with linear bottlenecks are efficient and accurate.
- Pretrained weights on ImageNet give a strong starting point even with only
  240 training images — this is the core idea behind transfer learning.

Two-stage training strategy
─────────────────────────────
Stage 1 – Feature Extraction
  The backbone is FROZEN.  Only the new classification head is trained.
  The backbone acts as a fixed feature extractor.
  This converges quickly and avoids destroying pretrained weights early on.

Stage 2 – Fine-Tuning
  We UNFREEZE the top layers of the backbone and train with a very small
  learning rate.  This lets the backbone specialise for leaf disease features
  while the earlier layers (basic edges, textures) remain stable.
"""

import tensorflow as tf
from preprocessing import IMG_SIZE, NUM_CLASSES


def build_model(
    num_classes: int = NUM_CLASSES,
    dropout_1: float = 0.3,
    dropout_2: float = 0.2,
    dense_units: int = 128,
) -> tf.keras.Model:
    """
    Build and return the full MobileNetV2 transfer-learning model.

    The model is returned in Stage-1 configuration:
      - MobileNetV2 backbone is FROZEN
      - Classification head is trainable

    Call prepare_for_finetuning() afterwards to move to Stage 2.
    """
    # ── 1. Load MobileNetV2 backbone ──────────────────────────────────────────
    # include_top=False  → remove the original 1000-class ImageNet head
    # weights="imagenet" → start from pretrained weights, not random
    # input_shape        → match our preprocessing pipeline (224×224 RGB)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    # Freeze the entire backbone for Stage 1
    base_model.trainable = False

    # ── 2. Build the classification head ─────────────────────────────────────
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="input_image")

    # Pass through backbone — training=False keeps BatchNorm layers in
    # inference mode even when we call model.fit() during Stage 1.
    # This is important: BatchNorm behaves differently in train vs infer mode.
    x = base_model(inputs, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    # After GAP: shape is (batch, 1280)  — 1280 is MobileNetV2's last channel count

    x = tf.keras.layers.Dropout(dropout_1, name="dropout_1")(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="dense_128")(x)
    x = tf.keras.layers.Dropout(dropout_2, name="dropout_2")(x)

    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="predictions"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="MobileNetV2_PlantDisease")

    return model, base_model


def compile_model(
    model: tf.keras.Model,
    learning_rate: float = 1e-3,
) -> None:
    """
    Compile the model in-place with Adam optimizer and sparse categorical crossentropy.

    Why sparse categorical crossentropy?
      Our labels are integers (0, 1, 2), not one-hot vectors.
      'sparse' means Keras handles the integer→one-hot conversion internally.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )


def prepare_for_finetuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    unfreeze_from_layer: int = 100,
    learning_rate: float = 1e-5,
) -> None:
    """
    Switch the model from Stage 1 (feature extraction) to Stage 2 (fine-tuning).

    Strategy:
    - MobileNetV2 has 154 layers total.
    - We unfreeze layers from index `unfreeze_from_layer` onwards.
    - The early layers learn universal features (edges, textures) that are
      useful for any vision task → keep them frozen to avoid catastrophic
      forgetting and to save computation.
    - The deeper layers learn more task-specific features → unfreeze these
      so they can adapt to leaf disease patterns.
    - Use a 100× smaller learning rate than Stage 1 to make tiny adjustments
      without destroying the pretrained weights.

    Args:
        model              : the full Keras model
        base_model         : the MobileNetV2 sub-model (to unfreeze layers in)
        unfreeze_from_layer: layers at this index and beyond will be unfrozen
        learning_rate      : very small LR for fine-tuning (default 1e-5)
    """
    base_model.trainable = True

    # Freeze all layers before the cutoff
    for layer in base_model.layers[:unfreeze_from_layer]:
        layer.trainable = False

    # Re-compile with the smaller learning rate
    # (must recompile after changing trainability)
    compile_model(model, learning_rate=learning_rate)

    trainable = sum(1 for l in base_model.layers if l.trainable)
    frozen    = len(base_model.layers) - trainable
    print(f"Fine-tuning: {trainable} backbone layers unfrozen, {frozen} frozen.")


def get_model_summary(model: tf.keras.Model) -> None:
    """Print a readable model summary."""
    model.summary(
        line_length=80,
        expand_nested=False,
        show_trainable=True,
    )


# ── Quick sanity-check when run directly ─────────────────────────────────────
if __name__ == "__main__":
    model, base_model = build_model()
    compile_model(model)
    get_model_summary(model)
    print(f"\nTotal params     : {model.count_params():,}")
    total_trainable  = sum(tf.size(w).numpy() for w in model.trainable_weights)
    total_frozen     = sum(tf.size(w).numpy() for w in model.non_trainable_weights)
    print(f"Trainable params : {total_trainable:,}  (classification head only)")
    print(f"Frozen params    : {total_frozen:,}    (MobileNetV2 backbone)")
