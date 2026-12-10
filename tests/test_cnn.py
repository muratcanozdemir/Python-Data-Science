import numpy as np

from pyds.cnn import build_cnn


def test_outputs_class_probabilities():
    images = np.random.default_rng(0).integers(0, 255, (2, 64, 64, 1)).astype("float32")
    probabilities = build_cnn(classes=3).predict(images, verbose=0)
    assert probabilities.shape == (2, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-5)
