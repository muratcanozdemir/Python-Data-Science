import numpy as np
import pytest
import torch

from pyds.vision import hyperspectral as h


def stand_in_scene(rows=90, cols=90, bands=103, seed=0):
    """Nine covers in nine blocks, each with its own spectrum plus noise, and an unlabelled border."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((rows, cols), np.int64)
    for c in range(9):
        r, k = divmod(c, 3)
        labels[r * rows // 3 + 1 : (r + 1) * rows // 3 - 1, k * cols // 3 + 1 : (k + 1) * cols // 3 - 1] = c + 1
    spectra = rng.normal(0, 1, (10, bands))
    cube = spectra[labels] + rng.normal(0, 0.3, (rows, cols, bands))
    return cube.astype(np.float32), labels


@pytest.mark.parametrize("protocol", h.SPLITS)
def test_splits_keep_train_and_test_apart_and_hold_every_cover(protocol):
    _, labels = stand_in_scene()
    train, test = h.SPLITS[protocol](labels, 0, per_class=50)
    assert not (train & test).any()
    assert (labels[train] > 0).all() and (labels[test] > 0).all()
    for c in range(1, 10):
        assert (labels[train] == c).sum() == 50
        assert (labels[test] == c).any()


@pytest.mark.parametrize("seed", range(4))
def test_no_test_window_touches_a_training_window_when_disjoint(seed):
    _, labels = stand_in_scene()
    train, test = h.disjoint_split(labels, seed, per_class=50)
    a, b = np.argwhere(train), np.argwhere(test)
    nearest = np.abs(a[None] - b[:, None]).max(axis=2).min()
    assert nearest >= h.WINDOW
    assert h.overlap_share(train, test) == 0
    assert h.overlap_share(*h.random_split(labels, seed, per_class=50)) > 0.9


def test_scores_on_a_table_worked_by_hand():
    truth = np.array([0, 0, 0, 1])
    predicted = np.array([0, 0, 1, 1])
    s = h.scores(truth, predicted, classes=2)
    assert s["OA"] == 0.75
    assert s["per_class"] == pytest.approx([2 / 3, 1.0])
    assert s["AA"] == pytest.approx(5 / 6)
    assert s["kappa"] == pytest.approx(0.5)


def test_windows_are_cut_around_the_pixel_and_mirrored_at_the_edge():
    image = np.arange(30, dtype=np.float32).reshape(5, 6, 1)
    cut = h.Windows(image, 3)(np.array([[2, 3], [0, 0]]))
    assert cut.shape == (2, 1, 3, 3)
    np.testing.assert_array_equal(cut[0, 0].numpy(), image[1:4, 2:5, 0])
    assert cut[1, 0, 0, 0] == image[1, 1, 0]


@pytest.mark.parametrize("name", h.NETWORKS)
def test_every_network_gives_one_score_per_cover(name):
    _, build, reads = h.NETWORKS[name]
    bands = 103 if reads == "bands" else h.COMPONENTS
    with torch.inference_mode():
        assert build(bands, 9).eval()(torch.randn(2, bands, h.WINDOW, h.WINDOW)).shape == (2, 9)


def test_turning_keeps_each_window_s_values_and_centre():
    x = torch.randn(32, 3, 9, 9)
    y = h.turn(x, torch.Generator().manual_seed(0))
    assert torch.equal(y[:, :, 4, 4], x[:, :, 4, 4])
    assert torch.equal(y.flatten(1).sort().values, x.flatten(1).sort().values)
    assert not torch.equal(y, x)


def test_a_run_learns_and_is_read_back(tmp_path, monkeypatch):
    scene = h.Scene(*stand_in_scene(), folder=tmp_path)
    for method in ("position only", "SVM", "SSFTT"):
        first = scene.run(method, "disjoint", 0, epochs=3, per_class=50)
        assert 0 <= first["OA"] <= 1 and first["tested"] > 0
    assert first["OA"] > 0.8
    monkeypatch.setattr(h, "train_network", None)  # a second call must not train
    assert scene.run("SSFTT", "disjoint", 0, epochs=3, per_class=50) == first


def test_a_linear_head_learns_from_frozen_features():
    cube, labels = stand_in_scene()
    scene = h.Scene(cube, labels)
    result = scene.run("features", "random", 0, per_class=50, features=scene.pca)
    assert result["OA"] > 0.9


def test_progress_is_logged_and_general_features_are_kept(tmp_path):
    from transformers import Dinov2Config, Dinov2Model

    cube, labels = stand_in_scene()
    scene = h.Scene(cube, labels, folder=tmp_path)
    config = Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=28)
    table = h.general_features(scene, Dinov2Model(config), tmp_path / "f.npy", side=28)
    assert table.shape == (90, 90, 32)
    assert not table[labels == 0].any() and table[labels > 0].any()
    np.testing.assert_array_equal(h.general_features(scene, None, tmp_path / "f.npy"), table)
    job = {"method": "position only", "protocol": "random", "seed": 0, "per_class": 50}
    (result,) = h.run_all(scene, [job], log=tmp_path / "log")
    assert result["method"] == "position only" and "1/1" in (tmp_path / "log").read_text()


def test_the_pretrained_encoder_is_read_without_running_code_from_the_file(tmp_path):
    import argparse

    from pyds.vision import hypersigma

    torch.manual_seed(0)
    saved = hypersigma.Encoder(width=16, depth=2, heads=2)
    weights = saved.state_dict() | {"mask_token": torch.zeros(1), "decoder_embed.weight": torch.zeros(1)}
    torch.save({"model": weights, "args": argparse.Namespace(epochs=1)}, tmp_path / "c.pth")
    encoder = hypersigma.read_encoder(tmp_path / "c.pth", width=16, depth=2, heads=2)
    cube, labels = stand_in_scene()
    table = h.hyperspectral_features(h.Scene(cube, labels), cube, encoder, tmp_path / "f.npy")
    assert table.shape == (90, 90, 16)
    assert not table[labels == 0].any() and table[labels > 0].any()
    with torch.inference_mode():
        x = torch.randn(1, hypersigma.BANDS, hypersigma.SIDE, hypersigma.SIDE)
        torch.testing.assert_close(encoder(x), saved.eval()(x))
