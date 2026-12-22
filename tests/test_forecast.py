import numpy as np

from pyds.forecasting.forecast import build_rnn, make_windows

PRICES = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.02, 200)))


def test_windows_never_include_the_target():
    data = make_windows(PRICES, window=5)
    returns = np.diff(np.log(PRICES)) / data.scale
    for i in (0, 17, len(data.y) - 1):
        np.testing.assert_allclose(data.X[i, :, 0], returns[i : i + 5])
        assert data.y[i] == returns[i + 5]


def test_prices_line_up():
    data = make_windows(PRICES, window=5)
    assert len(data.X) == len(data.y) == len(data.today) == len(data.actual)
    np.testing.assert_allclose(data.to_prices(data.y), data.actual)


def test_future_prices_do_not_change_the_scale():
    changed = PRICES.copy()
    changed[180:] *= np.linspace(1, 5, 20)
    assert make_windows(PRICES).scale == make_windows(changed).scale


def test_rnn_shape():
    assert build_rnn(window=5, units=4).output_shape == (None, 1)
