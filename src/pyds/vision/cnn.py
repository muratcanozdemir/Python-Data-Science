"""Convolutional classifiers for signals, as 64x64 grey-scale images or as spectra."""

import keras
from keras import layers


def build_cnn(classes=2):
    model = keras.Sequential([keras.Input((64, 64, 1)), layers.Rescaling(1 / 255)])
    for filters, kernel in [(32, 5), (64, 3), (128, 3), (256, 3)]:
        model.add(layers.Conv2D(filters, kernel, padding="same", activation="relu"))
        model.add(layers.MaxPooling2D(2, padding="same"))
    model.add(layers.Flatten())
    model.add(layers.Dense(2560, activation="relu"))
    model.add(layers.Dropout(0.6))
    model.add(layers.Dense(classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_spectrum_cnn(length, classes):
    """The same stack of layers in one dimension, for a spectrum of `length` values."""
    model = keras.Sequential([keras.Input((length, 1))])
    for filters, kernel in [(32, 5), (64, 3), (128, 3), (256, 3)]:
        model.add(layers.Conv1D(filters, kernel, padding="same", activation="relu"))
        model.add(layers.MaxPooling1D(2, padding="same"))
    model.add(layers.Flatten())
    model.add(layers.Dense(2560, activation="relu"))
    model.add(layers.Dropout(0.6))
    model.add(layers.Dense(classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    return model
