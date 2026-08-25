# Potato Leaf Disease Classifier 🌿

A complete deep-learning project that classifies potato leaf images into three categories:

| Class | Description |
|---|---|
| **Healthy** | No disease detected |
| **Early Blight** | *Alternaria solani* infection |
| **Late Blight** | *Phytophthora infestans* infection |

Built with **MobileNetV2 + Transfer Learning** on TensorFlow/Keras, deployed via a **Flask** web app.

---

## Project Structure

```
Plant_disease/
├── dataset/
│   ├── train/          (240 images — 80 per class)
│   ├── validation/     ( 30 images — 10 per class)
│   └── test/           ( 30 images — 10 per class)
│
├── models/
│   └── potato_disease_mobilenetv2.keras
│
├── src/
│   ├── prepare_dataset.py   # Build balanced 300-image subset
│   ├── preprocessing.py     # tf.data pipeline + augmentation
│   ├── model.py             # MobileNetV2 architecture
│   ├── train.py             # Two-stage training loop
│   ├── evaluate.py          # Test-set metrics + plots
│   └── predict.py           # Single-image CLI prediction
│
├── app/
│   ├── app.py               # Flask backend
│   ├── templates/index.html
│   └── static/
│       ├── style.css
│       └── script.js
│
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Set up the environment

```bash
# Python 3.13 recommended
python3.13 -m venv venv_tf
source venv_tf/bin/activate
pip install -r requirements.txt
```

### 2. Prepare the dataset

Download the dataset from Kaggle:
https://www.kaggle.com/datasets/muhammadardiputra/potato-leaf-disease-dataset

Extract it and set `SOURCE_DIR` in `src/prepare_dataset.py` to point at the extracted folder, then:

```bash
python src/prepare_dataset.py
```

### 3. Train the model

```bash
python src/train.py
```

Two-stage training:
- **Stage 1** (feature extraction): 15 epochs, LR=0.001, backbone frozen
- **Stage 2** (fine-tuning): 10 epochs, LR=0.00001, top backbone layers unfrozen

### 4. Evaluate on the test set

```bash
python src/evaluate.py
```

Outputs: classification report, confusion matrix PNG, training curves PNG.

### 5. Single-image prediction (CLI)

```bash
python src/predict.py --image path/to/leaf.jpg
```

Example output:
```
────────────────────────────
  Image      : leaf.jpg
  Prediction : Early Blight
  Confidence : 94.2 %

  All probabilities:
    Early_Blight :  94.20 %
    Healthy      :   3.10 %
    Late_Blight  :   2.70 %
────────────────────────────
```

### 6. Run the web app

```bash
python app/app.py
```

Open http://localhost:5000 and upload a leaf image.

---

## Model Architecture

```
Input (224×224×3)
  → MobileNetV2 backbone (pretrained on ImageNet, frozen in Stage 1)
  → GlobalAveragePooling2D
  → Dropout(0.3)
  → Dense(128, ReLU)
  → Dropout(0.2)
  → Dense(3, Softmax)   ← Early_Blight / Healthy / Late_Blight
```

**Why MobileNetV2?**  
Lightweight inverted-residual architecture. Pretrained ImageNet weights give
strong generalisation even with only 240 training images.

---

## Dataset

- **Source**: Kaggle — Potato Leaf Disease Dataset
- **Subset**: 300 images (100 per class), balanced
- **Split**: 80/10/10 (train/val/test)
- **Input size**: 224×224 RGB

---

## Tech Stack

| Component | Library |
|---|---|
| Deep learning | TensorFlow 2.21 + Keras 3 |
| Image processing | Pillow, OpenCV |
| Evaluation | scikit-learn |
| Visualisation | matplotlib |
| Web backend | Flask |
| Frontend | HTML + CSS + vanilla JS |
