"""
Train a MobileNetV2 classifier using HAM10000 metadata and images.

Expected input:
  data/HAM10000_metadata.csv
  data/images/   (all HAM10000 image JPG files)

Run:
  python train_model.py

The script saves:
  model/skin_model.keras
  model/labels.json

Training can take a while and may require a GPU. ImageNet weights may be
downloaded by TensorFlow on first run.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "HAM10000_metadata.csv"
IMAGE_DIRS = [ROOT / "data" / "images", ROOT / "data" / "HAM10000_images"]
MODEL_DIR = ROOT / "model"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 8
SEED = 42


def find_image(image_id):
    for folder in IMAGE_DIRS:
        candidate = folder / f"{image_id}.jpg"
        if candidate.exists():
            return str(candidate)
    return None


def load_and_preprocess(path, label):
    image_bytes = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image_bytes, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)
    return image, label


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {CSV_PATH}. Download HAM10000 metadata and place it there."
        )

    metadata = pd.read_csv(CSV_PATH)
    required = {"image_id", "dx"}
    if not required.issubset(metadata.columns):
        raise ValueError("Metadata CSV must contain image_id and dx columns.")

    metadata["path"] = metadata["image_id"].astype(str).apply(find_image)
    metadata = metadata.dropna(subset=["path"]).copy()
    if metadata.empty:
        raise FileNotFoundError(
            "No images found. Put all HAM10000 JPG images in data/images/."
        )

    labels = sorted(metadata["dx"].unique().tolist())
    label_to_index = {label: index for index, label in enumerate(labels)}
    metadata["label"] = metadata["dx"].map(label_to_index).astype(int)

    train_df, val_df = train_test_split(
        metadata,
        test_size=0.2,
        random_state=SEED,
        stratify=metadata["label"],
    )

    def make_dataset(frame, training=False):
        paths = frame["path"].values
        y = frame["label"].values.astype(np.int32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, y))
        if training:
            dataset = dataset.shuffle(len(frame), seed=SEED)
        dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            augmentation = tf.keras.Sequential([
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.08),
                layers.RandomZoom(0.10),
            ])
            dataset = dataset.map(
                lambda x, y: (augmentation(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df)

    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(labels)),
        y=train_df["label"].values,
    )
    class_weights = {i: float(weight) for i, weight in enumerate(class_weights_array)}

    base = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(labels), activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "skin_model.keras",
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    best_model = tf.keras.models.load_model(MODEL_DIR / "skin_model.keras")
    y_true = val_df["label"].values
    y_prob = best_model.predict(val_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    print("\nValidation classification report:")
    print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    with open(MODEL_DIR / "labels.json", "w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2)

    print(f"\nSaved model to: {MODEL_DIR / 'skin_model.keras'}")
    print(f"Saved labels to: {MODEL_DIR / 'labels.json'}")
    print("Important: evaluate with a suitable patient-level split before making clinical claims.")


if __name__ == "__main__":
    main()
