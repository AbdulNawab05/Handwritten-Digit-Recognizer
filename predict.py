"""
predict.py

Loads the trained CNN model and runs predictions on a given image.
Can be used as a library (import predict) or as a CLI tool:

    python predict.py path/to/digit.png
"""

import os
import sys

import numpy as np
import tensorflow as tf

from utils import preprocess_image_file, preprocess_image_array, get_top_k_predictions

MODEL_PATH = os.path.join("model", "digit_model.keras")

_model_cache = None  # Module-level cache so the model is loaded only once.


def load_model(model_path: str = MODEL_PATH) -> tf.keras.Model:
    """
    Load the trained Keras model from disk, caching it for reuse.

    Args:
        model_path: Path to the .keras model file.

    Returns:
        The loaded tf.keras.Model.

    Raises:
        FileNotFoundError: If no trained model exists at model_path.
    """
    global _model_cache

    if _model_cache is not None:
        return _model_cache

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found at '{model_path}'. "
            "Please run 'python train.py' first to train and save the model."
        )

    _model_cache = tf.keras.models.load_model(model_path)
    return _model_cache


def predict_digit_from_array(
    image_array: np.ndarray, model: tf.keras.Model = None
) -> dict:
    """
    Predict the digit contained in a raw grayscale NumPy image array.

    Args:
        image_array: 2D grayscale NumPy array (arbitrary size, 0-255).
        model: Optional pre-loaded model. If None, the cached model is used
            (loading it from disk on first call).

    Returns:
        Dictionary with keys:
            'digit': predicted digit (int)
            'confidence': confidence of the top prediction, as a percent (float)
            'top3': list of (digit, confidence_percent) tuples, length 3
    """
    if model is None:
        model = load_model()

    processed = preprocess_image_array(image_array)
    probabilities = model.predict(processed, verbose=0)[0]

    top3 = get_top_k_predictions(probabilities, k=3)
    predicted_digit, confidence = top3[0]

    return {
        "digit": predicted_digit,
        "confidence": confidence,
        "top3": top3,
    }


def predict_digit_from_file(image_path: str, model: tf.keras.Model = None) -> dict:
    """
    Predict the digit contained in an image file on disk.

    Args:
        image_path: Path to the image file.
        model: Optional pre-loaded model.

    Returns:
        Same dictionary format as predict_digit_from_array().
    """
    if model is None:
        model = load_model()

    processed = preprocess_image_file(image_path)
    probabilities = model.predict(processed, verbose=0)[0]

    top3 = get_top_k_predictions(probabilities, k=3)
    predicted_digit, confidence = top3[0]

    return {
        "digit": predicted_digit,
        "confidence": confidence,
        "top3": top3,
    }


def _print_result(result: dict) -> None:
    """Pretty-print a prediction result dictionary to the console."""
    print(f"\nPredicted Digit : {result['digit']}")
    print(f"Confidence      : {result['confidence']:.2f}%")
    print("Top 3 Predictions:")
    for digit, confidence in result["top3"]:
        print(f"   Digit {digit}: {confidence:.2f}%")


def main():
    """CLI entry point: python predict.py <image_path>"""
    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print(f"Error: file not found -> {image_path}")
        sys.exit(1)

    print(f"Loading model from '{MODEL_PATH}'...")
    model = load_model()

    print(f"Predicting digit for image: {image_path}")
    result = predict_digit_from_file(image_path, model=model)
    _print_result(result)


if __name__ == "__main__":
    main()
