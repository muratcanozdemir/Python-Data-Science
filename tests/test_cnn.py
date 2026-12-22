import numpy as np

from pyds.vision.cnn import build_cnn, build_spectrum_cnn


def test_outputs_class_probabilities():
    images = np.random.default_rng(0).integers(0, 255, (2, 64, 64, 1)).astype("float32")
    probabilities = build_cnn(classes=3).predict(images, verbose=0)
    assert probabilities.shape == (2, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-5)


def test_spectrum_network_outputs_class_probabilities():
    spectra = np.random.default_rng(0).standard_normal((2, 204, 1)).astype("float32")
    probabilities = build_spectrum_cnn(204, classes=3).predict(spectra, verbose=0)
    assert probabilities.shape == (2, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-5)
