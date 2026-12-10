"""A convolutional variational autoencoder for 28x28 grey-scale images."""

import keras
from keras import layers, ops


def build_encoder(latent=2):
    inputs = keras.Input((28, 28, 1))
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", strides=2)(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.Dense(32, activation="relu")(layers.Flatten()(x))
    return keras.Model(inputs, [layers.Dense(latent)(x), layers.Dense(latent)(x)], name="encoder")


def build_decoder(latent=2):
    inputs = keras.Input((latent,))
    x = layers.Reshape((14, 14, 64))(layers.Dense(14 * 14 * 64, activation="relu")(inputs))
    x = layers.Conv2DTranspose(32, 3, padding="same", activation="relu", strides=2)(x)
    return keras.Model(inputs, layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x), name="decoder")


def kl_divergence(mean, log_var):
    """Distance of each latent distribution from a standard normal."""
    return -0.5 * ops.sum(1 + log_var - ops.square(mean) - ops.exp(log_var), axis=1)


@keras.saving.register_keras_serializable("pyds")
class VAE(keras.Model):
    def __init__(self, encoder=None, decoder=None, latent=2, seed=None, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder or build_encoder(latent)
        self.decoder = decoder or build_decoder(latent)
        self.seeds = keras.random.SeedGenerator(seed)

    def call(self, images):
        mean, log_var = self.encoder(images)
        noise = keras.random.normal(ops.shape(mean), seed=self.seeds)
        rebuilt = self.decoder(mean + ops.exp(0.5 * log_var) * noise)
        self.add_loss(ops.mean(kl_divergence(mean, log_var)) / (28 * 28))
        return rebuilt
