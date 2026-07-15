"""
utils.py

Reusable helper functions shared across the project:
    - Image preprocessing (canvas / file -> model-ready tensor)
    - Plotting and saving training graphs
    - Confusion matrix / classification report visualization
    - Canvas -> NumPy array conversion helpers
"""

import os

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Safe for headless / non-GUI plotting during training
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)


# --------------------------------------------------------------------------- #
# Image preprocessing
# --------------------------------------------------------------------------- #
def preprocess_image_array(
    image_array: np.ndarray, invert_if_needed: bool = True
) -> np.ndarray:
    """
    Convert a raw grayscale image (arbitrary size, 0-255) into a
    normalized 28x28x1 tensor ready to be fed to the CNN.

    Args:
        image_array: 2D NumPy array (grayscale image), values in [0, 255].
        invert_if_needed: If True, automatically inverts the image when the
            background appears to be lighter than the foreground, so that
            the final image always matches MNIST's convention
            (white digit on black background).

    Returns:
        NumPy array of shape (1, 28, 28, 1), dtype float32, values in [0, 1].
    """
    img = image_array.copy()

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # MNIST convention: white digit (high values) on black background (low values).
    # If the mean pixel intensity is high, the background is likely light/white,
    # so we invert to match the training data distribution.
    if invert_if_needed and img.mean() > 127:
        img = 255 - img

    # Resize to the 28x28 input size expected by the model.
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize pixel values to [0, 1].
    img = img.astype("float32") / 255.0

    # Add batch and channel dimensions -> (1, 28, 28, 1)
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)

    return img


def preprocess_image_file(image_path: str) -> np.ndarray:
    """
    Load an image from disk and preprocess it for the model.

    Args:
        image_path: Path to an image file (PNG/JPG/etc.).

    Returns:
        NumPy array of shape (1, 28, 28, 1), ready for prediction.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")
    return preprocess_image_array(img)


def canvas_to_array(pil_image) -> np.ndarray:
    """
    Convert a PIL Image (as captured from the drawing canvas) into a
    grayscale NumPy array suitable for preprocess_image_array().

    Args:
        pil_image: PIL.Image.Image instance (mode 'L' or 'RGB').

    Returns:
        2D NumPy grayscale array.
    """
    gray = pil_image.convert("L")
    return np.array(gray)


# --------------------------------------------------------------------------- #
# Training visualization helpers
# --------------------------------------------------------------------------- #
def save_accuracy_loss_graphs(history, output_dir: str = "screenshots") -> None:
    """
    Plot and save training/validation accuracy and loss curves.

    Args:
        history: A tf.keras.callbacks.History object returned by model.fit().
        output_dir: Directory where the PNG graphs will be saved.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Accuracy graph ---
    plt.figure(figsize=(8, 6))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_graph.png"), dpi=150)
    plt.close()

    # --- Loss graph ---
    plt.figure(figsize=(8, 6))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_graph.png"), dpi=150)
    plt.close()


def save_confusion_matrix(y_true, y_pred, output_dir: str = "screenshots") -> None:
    """
    Compute and save a confusion matrix heatmap for the digit classes.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        output_dir: Directory where the confusion matrix PNG is saved.
    """
    os.makedirs(output_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))

    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Confusion Matrix - Test Set")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def save_classification_report(y_true, y_pred, output_dir: str = "screenshots") -> str:
    """
    Generate a classification report (precision/recall/F1 per class),
    print it, and save it as a text file.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        output_dir: Directory where the report .txt file is saved.

    Returns:
        The classification report as a string.
    """
    os.makedirs(output_dir, exist_ok=True)

    report = classification_report(y_true, y_pred, digits=4)
    print("\nClassification Report:\n")
    print(report)

    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    return report


def get_top_k_predictions(probabilities: np.ndarray, k: int = 3):
    """
    Given a softmax probability vector, return the top-k (digit, confidence)
    pairs sorted by descending confidence.

    Args:
        probabilities: 1D array of length 10 (softmax output for one sample).
        k: Number of top predictions to return.

    Returns:
        List of tuples: [(digit, confidence_percent), ...] length k.
    """
    top_indices = np.argsort(probabilities)[::-1][:k]
    return [(int(idx), float(probabilities[idx]) * 100.0) for idx in top_indices]
