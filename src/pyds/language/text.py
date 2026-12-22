"""Character-level text generation."""

import keras
import numpy as np
from keras import layers


def build_corpus(lines):
    """Join messages, dropping those with links or HTML escapes."""
    return " ".join(line for line in lines if "http" not in line and "&gt" not in line)


def vectorise(corpus, length=40, step=3, chars=None):
    """One-hot windows of `length` characters, each paired with the character that follows.

    Pass `chars` when encoding a slice of a larger text, so that every slice uses the same columns.
    """
    chars = chars or sorted(set(corpus))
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
    """Extend `seed_text`, which must be at least as long as the model's window.

    Works with models that read one-hot rows (the LSTM) and ones that read character numbers (the Transformer).
    """
    rng = rng or np.random.default_rng()
    one_hot = len(model.input_shape) == 3
    window = model.input_shape[1]
    index = {c: i for i, c in enumerate(chars)}
    text = seed_text
    for _ in range(length):
        ids = np.array([index[c] for c in text[-window:]])
        x = np.eye(len(chars))[ids] if one_hot else ids
        p = np.asarray(model.predict_on_batch(x[None]))[0]
        p = p if p.ndim == 1 else p[-1]  # the Transformer predicts at every position
        text += chars[sample_index(p, temperature, rng)]
    return text


# --- Where it went next: a small Transformer ---------------------------------------


def encode(corpus, chars):
    index = {c: i for i, c in enumerate(chars)}
    return np.array([index[c] for c in corpus], dtype=np.int32)


def windows(ids, length, step):
    """Inputs and the same windows shifted by one: a target at every position."""
    starts = np.arange(0, len(ids) - length, step)
    take = starts[:, None] + np.arange(length + 1)
    return ids[take[:, :-1]], ids[take[:, 1:]]


@keras.saving.register_keras_serializable("pyds")
class Positions(layers.Layer):
    """Add a learned vector for each position."""

    def build(self, shape):
        self.table = self.add_weight(shape=(shape[1], shape[2]), initializer="random_normal", name="table")

    def call(self, x):
        return x + self.table


def build_transformer(length, vocabulary, width=80, heads=4, blocks=3):
    """A decoder-only Transformer. Each position sees only itself and what came before."""
    inputs = keras.Input((length,), dtype="int32")
    x = Positions()(layers.Embedding(vocabulary, width)(inputs))
    for _ in range(blocks):
        y = layers.LayerNormalization()(x)
        y = layers.MultiHeadAttention(heads, width // heads)(y, y, use_causal_mask=True)
        x = layers.add([x, y])
        y = layers.LayerNormalization()(x)
        y = layers.Dense(width * 4, activation="gelu")(y)
        x = layers.add([x, layers.Dense(width)(y)])
    outputs = layers.Dense(vocabulary, activation="softmax")(layers.LayerNormalization()(x))
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(3e-3, clipnorm=1.0), loss="sparse_categorical_crossentropy")
    return model


def ngram_probabilities(train_ids, test_ids, positions, vocabulary, order=5, smoothing=0.05):
    """Counting baseline: probability of each test character given the `order - 1` before it.

    Backs off through shorter contexts, so an unseen context still gets a sensible guess.
    """
    counts = [{} for _ in range(order)]
    for size in range(order):
        for i in range(size, len(train_ids)):
            context = tuple(train_ids[i - size : i])
            table = counts[size].setdefault(context, np.zeros(vocabulary))
            table[train_ids[i]] += 1
    result = []
    for i in positions:
        p = np.full(vocabulary, 1 / vocabulary)
        for size in range(order):
            table = counts[size].get(tuple(test_ids[i - size : i]))
            if table is not None:
                p = (table + smoothing * vocabulary * p) / (table.sum() + smoothing * vocabulary)
        result.append(p[test_ids[i]])
    return np.array(result)


def bits_per_character(probabilities):
    """Average surprise at the true next character. Lower is better."""
    return float(-np.log2(np.asarray(probabilities, dtype=float) + 1e-12).mean())
