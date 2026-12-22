"""Chronos-2, a pretrained time-series model, used as it comes: no training on our data."""

from functools import cache

import numpy as np

from pyds.core.scoring import LEVELS

MODEL = "amazon/chronos-2"  # Apache-2.0
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


@cache
def _pipeline():
    from chronos import Chronos2Pipeline  # slow to import, and only needed here

    return Chronos2Pipeline.from_pretrained(MODEL, revision=REVISION, device_map="cpu")


def chronos_embeddings(series):
    """What the model's encoder makes of each series, averaged over its patches. Returns (series, width)."""
    import torch

    inputs = [torch.tensor(np.array(s, dtype=np.float32)) for s in series]
    embedded, _ = _pipeline().embed(inputs, batch_size=64)
    # the last two tokens are not patches of the series
    return np.stack([e[0, :-2].mean(axis=0).numpy() for e in embedded])


def chronos_quantiles(histories, horizon, levels=LEVELS):
    """Forecast each history on its own. Returns (histories, horizon, levels)."""
    import torch

    inputs = [torch.tensor(np.array(h, dtype=np.float32)) for h in histories]
    quantiles, _ = _pipeline().predict_quantiles(inputs, prediction_length=horizon, quantile_levels=list(levels))
    return np.stack([q[0].numpy() for q in quantiles])
