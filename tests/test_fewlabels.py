import numpy as np
import pytest
import torch

from pyds.vision.fewlabels import (
    Classifier,
    apply,
    augment,
    enlarge,
    features,
    fit_probe,
    hold_out,
    labelled,
    scratch_cnn,
    to_tensor,
    train,
)

LABELS = np.repeat([0, 1, 2], [40, 50, 60])


def test_test_images_are_never_drawn_for_training():
    pool, test = hold_out(LABELS, 10)
    assert not np.intersect1d(pool, test).size
    assert len(pool) + len(test) == len(LABELS)
    assert np.bincount(LABELS[test]).tolist() == [10, 10, 10]
    assert not np.intersect1d(labelled(LABELS, pool, 20, seed=1), test).size


def test_a_smaller_draw_is_part_of_a_larger_one():
    pool, _ = hold_out(LABELS, 10)
    few, many = labelled(LABELS, pool, 5, seed=0), labelled(LABELS, pool, 20, seed=0)
    assert np.bincount(LABELS[few]).tolist() == [5, 5, 5]
    assert len(set(few)) == 15 and set(few) <= set(many)
    assert set(few) != set(labelled(LABELS, pool, 5, seed=1))


def test_drawing_more_than_there_is_fails():
    pool, _ = hold_out(LABELS, 10)
    with pytest.raises(ValueError, match="only 30"):
        labelled(LABELS, pool, 31, seed=0)


def test_augment_only_turns_and_mirrors():
    x = torch.arange(32 * 3 * 4 * 4, dtype=torch.float).reshape(32, 3, 4, 4)
    out = augment(x, torch.Generator().manual_seed(0))
    assert not torch.equal(out, x)
    for before, after in zip(x, out, strict=True):
        turned = [torch.rot90(before, k, (1, 2)) for k in range(4)]
        assert any(torch.equal(after, t) or torch.equal(after, t.flip(2)) for t in turned)


@pytest.fixture(scope="module")
def coloured():
    """Three classes that differ only in which colour is strongest."""
    labels = np.repeat([0, 1, 2], 20)
    images = np.random.default_rng(0).integers(0, 80, (60, 32, 32, 3), dtype=np.uint8)
    for k in range(3):
        images[labels == k, :, :, k] += 150
    return images, labels


def test_scratch_network_learns_colours(coloured):
    images, labels = coloured
    torch.manual_seed(0)
    model = scratch_cnn(3, width=8)
    train(model, images, labels, 40, [(model.parameters(), 1e-2)], 16, seed=0)
    assert (apply(model.eval(), images).argmax(axis=1) == labels).mean() > 0.9


def test_classifier_trains_the_backbone_and_the_new_layer(coloured):
    from transformers import Dinov2Config, Dinov2Model

    images, labels = coloured
    torch.manual_seed(0)
    config = Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=28)
    backbone = Dinov2Model(config)
    model = Classifier(backbone, 3)
    before = [p.clone() for p in model.parameters()]
    groups = [(backbone.parameters(), 1e-3), (model.head.parameters(), 1e-2)]

    def small(x):
        return enlarge(x, 28)

    train(model, images, labels, 3, groups, 8, seed=0, prepare=small)
    changed = [not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True)]
    assert changed[-1] and any(changed[:-2])
    assert apply(lambda x: features(backbone, x), images[:4], prepare=small).shape == (4, 32)


def test_probe_chooses_a_penalty_and_fits(coloured):
    images, labels = coloured
    x = to_tensor(images).mean(dim=(2, 3)).numpy()
    probe = fit_probe(x, labels)
    assert probe.best_params_["logisticregression__alpha"] in (1e4, 1e3, 1e2, 1e1, 1.0)
    assert (probe.predict(x) == labels).all()
