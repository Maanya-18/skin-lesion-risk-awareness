from pathlib import Path
import json
import numpy as np
from PIL import Image, UnidentifiedImageError

MODEL_PATH = Path("model/skin_model.keras")
LABELS_PATH = Path("model/labels.json")
IMAGE_SIZE = (224, 224)

MODEL_CLASSES = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

_model = None
_model_error = None


def get_model_status():
    if not MODEL_PATH.exists():
        return False, "Trained model not found. Add model/skin_model.keras."
    try:
        load_model()
        return True, "Trained model loaded."
    except Exception as exc:
        return False, f"Model could not be loaded: {exc}"


def load_model():
    global _model, _model_error
    if _model is not None:
        return _model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No trained model found. Train the model using train_model.py and "
            "place the output at model/skin_model.keras."
        )
    try:
        from tensorflow.keras.models import load_model as keras_load_model
        _model = keras_load_model(MODEL_PATH)
        _model_error = None
        return _model
    except Exception as exc:
        _model_error = str(exc)
        raise RuntimeError(f"Unable to load Keras model: {_model_error}") from exc


def validate_image(image: Image.Image):
    if not isinstance(image, Image.Image):
        raise ValueError("Input must be a valid image.")
    if image.width < 32 or image.height < 32:
        raise ValueError("Image is too small. Please use an image at least 32 x 32 pixels.")
    if image.width > 8000 or image.height > 8000:
        raise ValueError("Image dimensions are too large for this prototype.")


def preprocess_image(image: Image.Image):
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    return preprocess_input(array)


def get_class_labels():
    if LABELS_PATH.exists():
        with open(LABELS_PATH, "r", encoding="utf-8") as file:
            labels = json.load(file)
        return labels
    return ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def predict_image(image: Image.Image):
    validate_image(image)
    model = load_model()
    processed = preprocess_image(image)
    predictions = np.asarray(model.predict(processed, verbose=0))[0]
    labels = get_class_labels()

    if len(predictions) != len(labels):
        raise ValueError(
            f"Model returned {len(predictions)} scores but {len(labels)} labels were found. "
            "Check model/labels.json."
        )

    best_index = int(np.argmax(predictions))
    class_code = str(labels[best_index]).lower()
    scores = {
        str(labels[index]).upper(): float(predictions[index])
        for index in range(len(labels))
    }
    return {
        "class_code": class_code.upper(),
        "class_name": MODEL_CLASSES.get(class_code, class_code),
        "confidence": float(predictions[best_index]),
        "scores": scores,
    }
