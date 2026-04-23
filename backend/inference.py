import json
from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
IMAGE_SIZE = (224, 224)

_model = None
_class_names = None


def _load_class_names():
    global _class_names
    if _class_names is not None:
        return _class_names

    if CLASS_NAMES_PATH.exists():
        _class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    else:
        _class_names = ["healthy", "leaf_spot", "blight", "rust", "powdery_mildew"]
    return _class_names


def _load_model():
    global _model
    if _model is not None:
        return _model

    if MODEL_PATH.exists():
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def _preprocess_image(image_path: Path):
    image = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_from_image(image_path: Path) -> Dict[str, object]:
    model = _load_model()
    class_names = _load_class_names()

    if model is None:
        return {
            "label": "model_not_trained",
            "confidence": 0.0,
            "top_predictions": [],
            "details": "Train the model first using backend/ml/train_model.py.",
        }

    batch = _preprocess_image(image_path)
    probs = model.predict(batch, verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    ranked_indices = np.argsort(probs)[::-1][:3]
    top_predictions = [
        {
            "label": class_names[int(i)],
            "confidence": round(float(probs[int(i)]), 4),
        }
        for i in ranked_indices
    ]

    return {
        "label": class_names[idx],
        "confidence": round(confidence, 4),
        "top_predictions": top_predictions,
        "details": "Image-based prediction from trained model.",
    }
