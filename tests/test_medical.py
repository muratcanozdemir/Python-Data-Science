import json

import numpy as np
import pytest

from pyds.vision import medical as m


def test_rgb_repeats_grey_images_and_keeps_colour_ones():
    grey = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    out = m.rgb(grey)
    assert out.shape == (2, 3, 3, 3) and (out[..., 0] == out[..., 2]).all() and (out[..., 1] == grey).all()
    colour = np.zeros((2, 3, 3, 3), np.uint8)
    assert m.rgb(colour) is colour


def test_shrink_averages_blocks_of_pixels():
    image = np.zeros((1, 4, 4), np.uint8)
    image[0, :2, :2] = [[10, 20], [30, 40]]
    out = m.shrink(image, 2)
    assert out.shape == (1, 2, 2, 3) and out[0, 0, 0, 0] == 25 and out[0, 1, 1, 0] == 0
    flat = np.full((1, 224, 224, 3), 77, np.uint8)
    assert (m.shrink(flat) == 77).all()


def test_draw_takes_up_to_per_class_of_each_class_and_is_repeatable():
    labels = np.array([0] * 50 + [1] * 5 + [2] * 20)
    index = m.draw(labels, 10, seed=3)
    assert np.bincount(labels[index]).tolist() == [10, 5, 10]  # class 1 has only five
    assert len(set(index)) == len(index)
    assert np.array_equal(index, m.draw(labels, 10, seed=3)) and not np.array_equal(index, m.draw(labels, 10, seed=4))


def test_scores_are_exact_for_perfect_and_for_tied_predictions():
    y = np.array([0, 0, 1, 1])
    assert m.score(y, np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]])) == {
        "auroc": 1.0,
        "balanced_accuracy": 1.0,
    }
    tied = m.score(y, np.full((4, 2), 0.5))
    assert tied["auroc"] == 0.5 and tied["balanced_accuracy"] == 0.5
    y3 = np.array([0, 1, 2, 0, 1, 2])
    assert m.score(y3, np.eye(3)[y3])["auroc"] == 1.0


def test_probe_separates_features_and_copes_with_three_images_per_class():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 3)
    x = rng.standard_normal((6, 20)) + 4 * y[:, None]
    probe = m.fit_probe(x, y)  # three images of each class: three folds
    test = rng.standard_normal((40, 20)) + 4 * np.repeat([0, 1], 20)[:, None]
    assert (probe.predict(test) == np.repeat([0, 1], 20)).mean() > 0.9


def test_a_network_from_scratch_learns_bright_against_dark():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 20)
    images = rng.integers(0, 60, (40, m.SIDE, m.SIDE, 3)).astype(np.uint8)
    images[y == 1] += 120
    model = m.train_scratch(images, y, 2, steps=40, batch=16, seed=0)
    test = rng.integers(0, 60, (20, m.SIDE, m.SIDE, 3)).astype(np.uint8)
    test[10:] += 120
    p = m.predict_scratch(model, test)
    assert p.shape == (20, 2) and np.allclose(p.sum(1), 1) and (p.argmax(1) == np.repeat([0, 1], 10)).mean() > 0.9


def test_one_run_is_kept_and_does_not_download_when_the_task_is_prepared(tmp_path):
    rng = np.random.default_rng(2)

    def part(n):
        y = rng.integers(0, 2, n)
        small = rng.integers(0, 50, (n, m.SIDE, m.SIDE, 3)).astype(np.uint8)
        small[y == 1] += 100
        return y, small, rng.standard_normal((n, 8)) + 3 * y[:, None]

    pool_y, pool_small, pool_f = part(60)
    test_y, test_small, test_f = part(40)
    np.savez(
        tmp_path / "prepared-breastmnist.npz",
        pool_labels=pool_y, test_labels=test_y, pool_small=pool_small, test_small=test_small,
        pool_features=pool_f, test_features=test_f,
    )  # fmt: skip
    lines = []
    first = m.one_run({"dataset": "breastmnist", "method": "probe", "per_class": 10, "seed": 0}, tmp_path, lines.append)
    assert first["labelled"] == 20 and first["auroc"] > 0.9 and len(lines) == 1
    again = m.one_run({"dataset": "breastmnist", "method": "probe", "per_class": 10, "seed": 0}, tmp_path, lines.append)
    assert again == first and len(lines) == 1  # read back, not run again
    assert json.loads((tmp_path / "runs" / "breastmnist-probe-10-seed0.json").read_text()) == first
    whole = m.one_run(
        {"dataset": "breastmnist", "method": "pixels", "per_class": "all", "seed": 0}, tmp_path, lines.append
    )
    assert whole["labelled"] == 60
    with pytest.raises(ValueError):
        m.one_run({"dataset": "breastmnist", "method": "nonsense", "per_class": 3, "seed": 0}, tmp_path)
