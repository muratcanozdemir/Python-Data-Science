import numpy as np
import pytest

from pyds.vision.flow import FlowBatches, build_velocity_net, frechet_distance, interpolate, sample


def test_interpolation_ends_and_velocity():
    noise, image = np.array([1.0, -1.0]), np.array([3.0, 5.0])
    np.testing.assert_array_equal(interpolate(noise, image, 0)[0], noise)
    np.testing.assert_array_equal(interpolate(noise, image, 1)[0], image)
    np.testing.assert_array_equal(interpolate(noise, image, 0.5)[1], image - noise)


def test_batches():
    batches = FlowBatches(np.ones((10, 28, 28, 1), dtype="float32"), batch_size=4)
    (point, t), velocity = batches[2]
    assert len(batches) == 3
    assert point.shape == velocity.shape == (2, 28, 28, 1)
    assert ((t >= 0) & (t < 1)).all()
    # point + (1 - t) * velocity must land on the image
    np.testing.assert_allclose(point + (1 - t[:, :, None, None]) * velocity, 1, rtol=1e-5)


class ConstantTarget:
    """The exact velocity field when every image is white."""

    def predict(self, inputs, **_):
        x, t = inputs
        return (1 - x) / (1 - t[:, :, None, None])


def test_sampler_follows_a_known_field():
    np.testing.assert_allclose(sample(ConstantTarget(), count=3, steps=20), 1, atol=1e-4)


def test_velocity_net_shape():
    net = build_velocity_net(width=8)
    out = net.predict((np.zeros((2, 28, 28, 1)), np.zeros((2, 1))), verbose=0)
    assert out.shape == (2, 28, 28, 1)


def test_frechet_distance():
    a = np.random.default_rng(0).normal(size=(500, 4))
    assert frechet_distance(a, a) == pytest.approx(0, abs=1e-6)
    assert frechet_distance(a, a + 2) == pytest.approx(16, rel=1e-6)
