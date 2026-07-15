"""
train.py

Full training pipeline for the Handwritten Digit Recognizer.

Steps performed:
    1. Download the MNIST dataset automatically (via tf.keras.datasets).
    2. Normalize and reshape the images.
    3. Split off a validation set from the training data.
    4. Build the CNN (see model.py).
    5. Train with EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau.
    6. Evaluate on the held-out test set.
    7. Save accuracy/loss graphs, a confusion matrix, and a classification
       report to the screenshots/ directory.
    8. Save the final trained model to model/digit_model.keras.

Usage:
    python train.py
"""

import os

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from model import build_model
from utils import (
    save_accuracy_loss_graphs,
    save_confusion_matrix,
    save_classification_report,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "digit_model.keras")
SCREENSHOTS_DIR = "screenshots"

BATCH_SIZE = 128
MAX_EPOCHS = 50
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42


def load_and_prepare_data():
    """
    Download MNIST, normalize pixel values, reshape for the CNN, and
    split the training data into train/validation sets.

    Returns:
        (x_train, y_train, x_val, y_val, x_test, y_test)
    """
    print("Downloading / loading MNIST dataset...")
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalize pixel values to the [0, 1] range.
    x_train_full = x_train_full.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Add the channel dimension: (N, 28, 28) -> (N, 28, 28, 1)
    x_train_full = np.expand_dims(x_train_full, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # Split a validation set out of the training data.
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=VALIDATION_SPLIT,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )

    print(f"Train samples:      {x_train.shape[0]}")
    print(f"Validation samples: {x_val.shape[0]}")
    print(f"Test samples:       {x_test.shape[0]}")

    return x_train, y_train, x_val, y_val, x_test, y_test


def get_callbacks():
    """
    Build the list of Keras callbacks used during training.

    Returns:
        List of tf.keras.callbacks.Callback instances.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1,
    )

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )

    return [early_stopping, checkpoint, reduce_lr]


def main():
    """Run the full training pipeline end to end."""
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

    # 1-3: Load and prepare the data
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_prepare_data()

    # 4: Build the model
    print("\nBuilding CNN model...")
    model = build_model(input_shape=x_train.shape[1:], num_classes=10)
    model.summary()

    # 5: Train
    print("\nStarting training...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=1,
    )

    # Ensure the best weights (from EarlyStopping's restore_best_weights) are saved,
    # even if ModelCheckpoint's last save wasn't the final restored state.
    model.save(MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    # 6: Evaluate on the test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nFinal Test Loss:     {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_accuracy * 100:.2f}%")

    # 7: Generate and save visualizations
    print("\nGenerating training graphs...")
    save_accuracy_loss_graphs(history, output_dir=SCREENSHOTS_DIR)

    print("Generating confusion matrix and classification report...")
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    save_confusion_matrix(y_test, y_pred, output_dir=SCREENSHOTS_DIR)
    save_classification_report(y_test, y_pred, output_dir=SCREENSHOTS_DIR)

    print("\nTraining pipeline complete.")
    print(f"Graphs and reports saved in: {SCREENSHOTS_DIR}/")
    print(f"Trained model saved at:      {MODEL_PATH}")


if __name__ == "__main__":
    main()
