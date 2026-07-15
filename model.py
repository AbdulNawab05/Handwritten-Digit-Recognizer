"""
model.py

Defines the Convolutional Neural Network (CNN) architecture used to
classify handwritten digits (0-9) from the MNIST dataset.

Architecture:
    Input (28x28x1)
      -> Conv2D(32) -> BatchNorm -> ReLU -> MaxPool -> Dropout
      -> Conv2D(64) -> BatchNorm -> ReLU -> MaxPool -> Dropout
      -> Flatten -> Dense(128) -> Dropout -> Dense(10, Softmax)
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(
    input_shape: tuple = (28, 28, 1), num_classes: int = 10
) -> tf.keras.Model:
    """
    Build and compile the CNN used for digit classification.

    Args:
        input_shape: Shape of a single input image (height, width, channels).
        num_classes: Number of output classes (10 digits: 0-9).

    Returns:
        A compiled tf.keras.Model ready for training.
    """
    model = models.Sequential(name="digit_recognizer_cnn")

    # Input layer
    model.add(layers.Input(shape=input_shape))

    # --- First convolutional block ---
    model.add(layers.Conv2D(32, kernel_size=(3, 3), padding="same", name="conv2d_1"))
    model.add(layers.BatchNormalization(name="batchnorm_1"))
    model.add(layers.Activation("relu", name="relu_1"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_1"))
    model.add(layers.Dropout(0.25, name="dropout_1"))

    # --- Second convolutional block ---
    model.add(layers.Conv2D(64, kernel_size=(3, 3), padding="same", name="conv2d_2"))
    model.add(layers.BatchNormalization(name="batchnorm_2"))
    model.add(layers.Activation("relu", name="relu_2"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_2"))
    model.add(layers.Dropout(0.25, name="dropout_2"))

    # --- Fully connected head ---
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(128, activation="relu", name="dense_1"))
    model.add(layers.Dropout(0.5, name="dropout_3"))
    model.add(layers.Dense(num_classes, activation="softmax", name="output"))

    # --- Compile ---
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    # Quick sanity check: build the model and print its summary.
    net = build_model()
    net.summary()
