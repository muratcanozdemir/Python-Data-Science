import keras
import numpy as np

from pyds.vision.vae import VAE, kl_divergence


def test_kl_is_zero_for_a_standard_normal():
    zeros = np.zeros((3, 2), dtype="float32")
    np.testing.assert_allclose(kl_divergence(zeros, zeros), 0)
    assert (np.asarray(kl_divergence(zeros + 1, zeros)) > 0).all()


def test_rebuilds_images_and_trains():
    keras.utils.set_random_seed(0)
    images = np.random.default_rng(0).random((8, 28, 28, 1)).astype("float32")
    vae = VAE(latent=2, seed=0)
    vae.compile(optimizer="adam", loss="binary_crossentropy")
    history = vae.fit(images, images, epochs=3, batch_size=8, verbose=0)
    assert vae.predict(images, verbose=0).shape == images.shape
    assert history.history["loss"][-1] < history.history["loss"][0]
    assert vae.losses  # the KL term was added


def test_save_and_load(tmp_path):
    images = np.zeros((2, 28, 28, 1), dtype="float32")
    vae = VAE(latent=2)
    vae(images)
    path = tmp_path / "vae.weights.h5"
    vae.save_weights(path)
    other = VAE(latent=2)
    other(images)
    other.load_weights(path)
    means = [m.encoder.predict(images, verbose=0)[0] for m in (vae, other)]
    np.testing.assert_array_equal(*means)
