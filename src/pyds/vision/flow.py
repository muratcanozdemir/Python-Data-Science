"""Flow matching: learn a velocity field that carries noise to images."""

import keras
import numpy as np
from keras import layers, ops
from scipy.linalg import sqrtm


def interpolate(noise, images, t):
    """A point on the straight line from noise (t=0) to an image (t=1), and the velocity along it."""
    return (1 - t) * noise + t * images, images - noise


def _block(x, time, channels):
    x = layers.Conv2D(channels, 3, padding="same")(x)
    x = layers.add([x, layers.Reshape((1, 1, channels))(layers.Dense(channels)(time))])
    x = layers.Activation("silu")(layers.GroupNormalization(8)(x))
    return layers.Conv2D(channels, 3, padding="same", activation="silu")(x)


@keras.saving.register_keras_serializable("pyds")
class TimeFeatures(layers.Layer):
    """Sines and cosines of t, so the network can tell nearby times apart."""

    def call(self, t):
        angles = t * ops.cast(2 ** np.arange(8) * np.pi, "float32")
        return ops.concatenate([ops.sin(angles), ops.cos(angles)], axis=-1)


def build_velocity_net(width=32):
    """A small U-Net taking (image, time) and returning a velocity for every pixel."""
    image, t = keras.Input((28, 28, 1)), keras.Input((1,))
    time = layers.Dense(width * 4, activation="silu")(TimeFeatures()(t))
    high = _block(image, time, width)
    middle = _block(layers.AveragePooling2D(2)(high), time, width * 2)
    low = _block(layers.AveragePooling2D(2)(middle), time, width * 4)
    x = _block(layers.concatenate([layers.UpSampling2D(2)(low), middle]), time, width * 2)
    x = _block(layers.concatenate([layers.UpSampling2D(2)(x), high]), time, width)
    model = keras.Model([image, t], layers.Conv2D(1, 3, padding="same")(x))
    model.compile(optimizer=keras.optimizers.Adam(2e-3), loss="mse")
    return model


class FlowBatches(keras.utils.PyDataset):
    """Pairs each image with fresh noise and a random time. Images are scaled to [-1, 1]."""

    def __init__(self, images, batch_size=128, seed=0):
        super().__init__()
        self.images, self.batch_size = images * 2 - 1, batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(images))

    def __len__(self):
        return int(np.ceil(len(self.images) / self.batch_size))

    def __getitem__(self, i):
        batch = self.images[self.order[i * self.batch_size : (i + 1) * self.batch_size]]
        noise = self.rng.standard_normal(batch.shape).astype("float32")
        t = self.rng.random((len(batch), 1, 1, 1)).astype("float32")
        point, velocity = interpolate(noise, batch, t)
        return (point, t[:, :, 0, 0]), velocity

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.images))


def sample(velocity, count, steps=50, seed=0, batch_size=256):
    """Follow the velocity field from noise to images in [0, 1], using the midpoint method."""
    x = np.random.default_rng(seed).standard_normal((count, 28, 28, 1)).astype("float32")
    dt = 1 / steps
    for step in range(steps):
        t = np.full((count, 1), step * dt, dtype="float32")
        halfway = x + velocity.predict((x, t), batch_size=batch_size, verbose=0) * dt / 2
        x = x + velocity.predict((halfway, t + dt / 2), batch_size=batch_size, verbose=0) * dt
    return np.clip((x + 1) / 2, 0, 1)


def frechet_distance(a, b):
    """Distance between two sets of feature vectors, each summarised as a Gaussian. 0 means identical."""
    mean_gap = a.mean(axis=0) - b.mean(axis=0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cross = np.real(sqrtm(cov_a @ cov_b))
    return float(mean_gap @ mean_gap + np.trace(cov_a + cov_b - 2 * cross))


def build_digit_classifier():
    """Only used as a judge: its last hidden layer, "features", describes what a digit looks like."""
    inputs = keras.Input((28, 28, 1))
    x = layers.MaxPooling2D(2)(layers.Conv2D(32, 3, activation="relu")(inputs))
    x = layers.MaxPooling2D(2)(layers.Conv2D(64, 3, activation="relu")(x))
    features = layers.Dense(64, activation="relu", name="features")(layers.Flatten()(x))
    model = keras.Model(inputs, layers.Dense(10, activation="softmax")(features))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
