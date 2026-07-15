import os
from typing import Any, Tuple

import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import Xception
    from tensorflow.keras.applications.xception import preprocess_input
    from tensorflow.keras.preprocessing import image_dataset_from_directory
except ModuleNotFoundError:  # pragma: no cover - exercised in fallback test
    tf = None
    layers = None
    models = None
    Xception = None
    preprocess_input = None
    image_dataset_from_directory = None


CLASS_NAMES = ["No Rain", "Light Rain", "Heavy Rain"]

CLOUD_GENERA_TO_RAINFALL = {
    "Ci": "No to Low Rain",
    "Cs": "No to Low Rain",
    "Cc": "No to Low Rain",
    "Ac": "No to Low Rain",
    "As": "Low to Medium Rain",
    "Sc": "Low to Medium Rain",
    "St": "Low to Medium Rain",
    "Ns": "Low to Medium Rain",
    "Cb": "Medium to Heavy Rain",
    "Cu": "Medium to Heavy Rain",
    "Ct": "Medium to Heavy Rain",
}

RAINFALL_TO_ADVISORY = {
    "No to Low Rain": "Sky conditions appear stable. Light precipitation is unlikely, but keep an eye on changing cloud structure.",
    "Low to Medium Rain": "Cloud cover suggests possible light to moderate rainfall. A light umbrella or rain jacket would be prudent.",
    "Medium to Heavy Rain": "Conditions indicate a high chance of heavy rainfall or thunderstorms. Secure outdoor assets and avoid exposed areas.",
}


def map_cloud_genera_to_rainfall_category(cloud_genera: str) -> str:
    """Map a cloud genera to the notebook's rainfall-risk category."""
    key = cloud_genera.strip().upper()
    if key in CLOUD_GENERA_TO_RAINFALL:
        return CLOUD_GENERA_TO_RAINFALL[key]
    if cloud_genera in CLOUD_GENERA_TO_RAINFALL:
        return CLOUD_GENERA_TO_RAINFALL[cloud_genera]
    return "No to Low Rain"


def get_rainfall_advisory(rainfall_category: str) -> str:
    """Return a notebook-style advisory message for a rainfall category."""
    return RAINFALL_TO_ADVISORY.get(rainfall_category, RAINFALL_TO_ADVISORY["No to Low Rain"])


def _require_tensorflow() -> Any:
    if tf is None:
        raise ImportError("TensorFlow is not installed. Install tensorflow to train or predict with the model pipeline.")
    return tf


def create_dataset_from_directory(
    data_dir: str,
    img_size: Tuple[int, int] = (299, 299),
    batch_size: int = 32,
    validation_split: float = 0.2,
) -> Tuple[Any, list[str]]:
    """Create training and validation datasets from a directory structure."""
    _require_tensorflow()
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    dataset = image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        image_size=img_size,
        batch_size=batch_size,
        validation_split=validation_split,
        subset="training" if validation_split > 0 else None,
        seed=42,
        color_mode="rgb",
        class_names=CLASS_NAMES,
    )

    class_names = dataset.class_names
    if len(class_names) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} classes, found {len(class_names)}: {class_names}"
        )

    return dataset, class_names


def build_xception_transfer_model(
    input_shape: Tuple[int, int, int] = (299, 299, 3),
    num_classes: int = 3,
) -> Any:
    """Build a transfer-learning model based on Xception."""
    _require_tensorflow()
    base_model = Xception(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs)


def train_model(
    data_dir: str,
    output_path: str = "xception_rainfall_model.keras",
    epochs: int = 5,
    batch_size: int = 32,
) -> dict:
    """Train a simple transfer-learning model and save it to disk."""
    _require_tensorflow()
    train_ds, class_names = create_dataset_from_directory(
        data_dir,
        img_size=(299, 299),
        batch_size=batch_size,
        validation_split=0.2,
    )

    model = build_xception_transfer_model()
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(train_ds, epochs=epochs, verbose=1)
    model.save(output_path)

    return {
        "class_names": class_names,
        "output_path": output_path,
        "history": history.history,
    }


def predict_image(image_path: str, model_path: str = "xception_rainfall_model.keras") -> Tuple[str, float]:
    """Load a saved model and classify a single image."""
    _require_tensorflow()
    model = tf.keras.models.load_model(model_path)
    img = tf.keras.utils.load_img(image_path, target_size=(299, 299))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    prediction = model.predict(img_array, verbose=0)[0]
    index = int(np.argmax(prediction))
    confidence = float(prediction[index]) * 100
    return CLASS_NAMES[index], confidence
