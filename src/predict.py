"""
predict.py
----------
Run a single-image prediction from the command line.

Usage:
    python src/predict.py --image path/to/leaf.jpg

Example output:
    ─────────────────────────────────
    Image      : potato_leaf.jpg
    Prediction : Early Blight
    Confidence : 94.2 %

    All probabilities:
      Early_Blight :  94.20 %
      Healthy      :   3.10 %
      Late_Blight  :   2.70 %
    ─────────────────────────────────
"""

import argparse
import os
import sys
import pathlib

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import IMG_SIZE

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
MODEL_PATH   = PROJECT_ROOT / "models" / "potato_disease_mobilenetv2.keras"

# Class labels in the same alphabetical order used during training
CLASS_NAMES = ["Early_Blight", "Healthy", "Late_Blight"]

# Human-friendly display names
DISPLAY_NAMES = {
    "Early_Blight": "Early Blight",
    "Healthy":      "Healthy",
    "Late_Blight":  "Late Blight",
}
# ──────────────────────────────────────────────────────────────────────────────


def load_model(model_path: pathlib.Path) -> tf.keras.Model:
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        print("  Train the model first with: python src/train.py")
        sys.exit(1)
    return tf.keras.models.load_model(str(model_path))


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess a single image for inference.

    Steps:
    1. Read raw bytes from disk.
    2. Decode JPEG/PNG to a (H, W, 3) uint8 tensor.
    3. Resize to 224×224 (bilinear interpolation).
    4. Apply MobileNetV2 normalisation: pixel = (pixel / 127.5) - 1
    5. Add batch dimension → (1, 224, 224, 3)
    """
    raw   = tf.io.read_file(image_path)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    image = tf.expand_dims(image, axis=0)   # add batch dimension
    return image.numpy()


def predict(model: tf.keras.Model, image_path: str) -> dict:
    """
    Run inference on a single image.

    Returns a dict with:
        predicted_class   : str   e.g. "Early_Blight"
        display_name      : str   e.g. "Early Blight"
        confidence        : float e.g. 0.942
        probabilities     : dict  {class_name: probability}
    """
    img_array  = preprocess_image(image_path)
    probs      = model.predict(img_array, verbose=0)[0]   # shape: (3,)
    class_idx  = int(np.argmax(probs))

    return {
        "predicted_class": CLASS_NAMES[class_idx],
        "display_name":    DISPLAY_NAMES[CLASS_NAMES[class_idx]],
        "confidence":      float(probs[class_idx]),
        "probabilities":   {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
    }


def print_result(image_path: str, result: dict) -> None:
    line = "─" * 40
    print(f"\n{line}")
    print(f"  Image      : {pathlib.Path(image_path).name}")
    print(f"  Prediction : {result['display_name']}")
    print(f"  Confidence : {result['confidence'] * 100:.1f} %")
    print(f"\n  All probabilities:")
    for cls, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 30)
        print(f"    {cls:<14} : {prob * 100:6.2f} %  {bar}")
    print(line + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Predict potato leaf disease from a single image."
    )
    parser.add_argument(
        "--image", "-i",
        required=True,
        help="Path to the input leaf image (JPEG or PNG).",
    )
    parser.add_argument(
        "--model",
        default=str(MODEL_PATH),
        help=f"Path to the .keras model file. Default: {MODEL_PATH}",
    )
    args = parser.parse_args()

    if not pathlib.Path(args.image).exists():
        print(f"[ERROR] Image not found: {args.image}")
        sys.exit(1)

    model  = load_model(pathlib.Path(args.model))
    result = predict(model, args.image)
    print_result(args.image, result)


if __name__ == "__main__":
    main()
