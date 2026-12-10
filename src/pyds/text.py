"""Character-level text generation."""

import keras
import numpy as np
from keras import layers


def build_corpus(lines):
    """Join messages, dropping those with links or HTML escapes."""
    return " ".join(line for line in lines if "http" not in line and "&gt" not in line)


def vectorise(corpus, length=40, step=3):
    """One-hot windows of `length` characters, each paired with the character that follows."""
    chars = sorted(set(corpus))
    index = {c: i for i, c in enumerate(chars)}
    starts = range(0, len(corpus) - length, step)
    X = np.zeros((len(starts), length, len(chars)), dtype=bool)
    y = np.zeros((len(starts), len(chars)), dtype=bool)
    for row, start in enumerate(starts):
        for t, char in enumerate(corpus[start : start + length]):
            X[row, t, index[char]] = True
        y[row, index[corpus[start + length]]] = True
    return X, y, chars


def sample_index(probabilities, temperature, rng):
    """Draw an index. Low temperatures favour the most likely one."""
    logits = np.log(np.asarray(probabilities, dtype=float) + 1e-12) / temperature
    p = np.exp(logits - logits.max())
    return int(rng.choice(len(p), p=p / p.sum()))


def build_lstm(length, vocabulary, units=128):
    model = keras.Sequential(
        [
            keras.Input((length, vocabulary)),
            layers.LSTM(units, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(units),
            layers.Dropout(0.2),
            layers.Dense(vocabulary, activation="softmax"),
        ]
    )
    model.compile(optimizer=keras.optimizers.RMSprop(0.01), loss="categorical_crossentropy")
    return model


def generate(model, chars, seed_text, length=100, temperature=0.2, rng=None):
    """Extend `seed_text`, which must be at least as long as the model's window."""
    rng = rng or np.random.default_rng()
    window = model.input_shape[1]
    index = {c: i for i, c in enumerate(chars)}
    text = seed_text
    for _ in range(length):
        x = np.zeros((1, window, len(chars)))
        for t, char in enumerate(text[-window:]):
            x[0, t, index[char]] = 1
        text += chars[sample_index(model.predict(x, verbose=0)[0], temperature, rng)]
    return text
