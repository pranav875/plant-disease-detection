"""
app.py
------
Flask web application for the Potato Leaf Disease Classifier.

Architecture:
  User browser  →  /          (serves index.html)
  User uploads  →  POST /predict  (receives image, returns JSON result)

Run from the project root:
    python app/app.py

Then open http://localhost:5000 in your browser.
"""

import os
import sys
import pathlib
import io

import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from PIL import Image

# ── Add src/ to path so we can import preprocessing ──────────────────────────
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from preprocessing import IMG_SIZE

# ── Flask app setup ───────────────────────────────────────────────────────────
# template_folder points at app/templates/
# static_folder    points at app/static/
app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_PATH   = PROJECT_ROOT / "models" / "potato_disease_mobilenetv2.keras"
CLASS_NAMES  = ["Early_Blight", "Healthy", "Late_Blight"]
DISPLAY_NAMES = {
    "Early_Blight": "Early Blight",
    "Healthy":      "Healthy",
    "Late_Blight":  "Late Blight",
}
DISEASE_INFO = {
    "Healthy": "The leaf appears healthy. No disease signs detected.",
    "Early_Blight": (
        "Early Blight (Alternaria solani): dark brown spots with concentric "
        "rings, usually starting on older leaves. Improve air circulation and "
        "avoid overhead watering."
    ),
    "Late_Blight": (
        "Late Blight (Phytophthora infestans): pale green or yellow patches "
        "turning brown, often with white mold on the underside. Remove and "
        "destroy affected tissue immediately."
    ),
}
MAX_UPLOAD_MB = 10
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ──────────────────────────────────────────────────────────────────────────────

# Load model once at startup (not on every request — that would be slow)
print(f"Loading model from {MODEL_PATH} ...")
if not MODEL_PATH.exists():
    print(
        "[WARNING] Model file not found. Train the model first.\n"
        "  Run: python src/train.py"
    )
    model = None
else:
    model = tf.keras.models.load_model(str(MODEL_PATH))
    print("Model loaded successfully.")


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Convert raw image bytes → preprocessed numpy array ready for the model.

    We use Pillow here (instead of tf.io) because the input comes from an
    HTTP request as raw bytes, not as a file path.

    Steps:
    1. Decode bytes with Pillow
    2. Convert to RGB (handles RGBA, grayscale, etc.)
    3. Resize to 224×224
    4. Convert to float32 numpy array
    5. Apply MobileNetV2 normalisation: pixel = (pixel / 127.5) - 1
    6. Add batch dimension
    """
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pil_image = pil_image.resize(IMG_SIZE, Image.BILINEAR)
    img_array = np.array(pil_image, dtype=np.float32)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)   # (1, 224, 224, 3)
    return img_array


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept a multipart/form-data POST with an image file.
    Return JSON:
    {
        "success": true,
        "prediction": "Early Blight",
        "confidence": 94.2,
        "probabilities": {
            "Early Blight": 94.2,
            "Healthy": 3.1,
            "Late Blight": 2.7
        },
        "info": "Early Blight (Alternaria solani): ..."
    }
    """
    if model is None:
        return jsonify({"success": False, "error": "Model not loaded. Train first."}), 503

    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image file in request."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "Empty filename."}), 400

    ext = pathlib.Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({
            "success": False,
            "error": f"Unsupported file type '{ext}'. Use JPG or PNG."
        }), 400

    # Read image bytes (limit size)
    image_bytes = file.read()
    if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        return jsonify({
            "success": False,
            "error": f"File too large (max {MAX_UPLOAD_MB} MB)."
        }), 413

    try:
        img_array = preprocess_image_bytes(image_bytes)
        probs     = model.predict(img_array, verbose=0)[0]   # (3,)
        class_idx = int(np.argmax(probs))
        class_key = CLASS_NAMES[class_idx]

        # Build probability dict with display names, rounded to 1 decimal
        prob_dict = {
            DISPLAY_NAMES[CLASS_NAMES[i]]: round(float(probs[i]) * 100, 1)
            for i in range(len(CLASS_NAMES))
        }

        return jsonify({
            "success":       True,
            "prediction":    DISPLAY_NAMES[class_key],
            "confidence":    round(float(probs[class_idx]) * 100, 1),
            "probabilities": prob_dict,
            "info":          DISEASE_INFO[class_key],
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/health")
def health():
    """Simple health-check endpoint."""
    return jsonify({
        "status":       "ok",
        "model_loaded": model is not None,
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n─────────────────────────────────────────────────")
    print("  Potato Leaf Disease Classifier — Web App")
    print("  http://localhost:8080")
    print("─────────────────────────────────────────────────\n")
    app.run(debug=True, host="0.0.0.0", port=8080)
