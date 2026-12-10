"""Early warning of rare events with an autoencoder trained on normal data."""

import keras
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def curve_shift(df, rows, label="y"):
    """Mark the `rows` rows before each event, then drop the event rows themselves."""
    early = sum(df[label].shift(-k, fill_value=0) for k in range(1, rows + 1))
    return df.assign(**{label: (early > 0).astype(int)})[df[label] == 0]


def prepare(df, seed=123, label="y"):
    """Split into train, validation and test, scaled on the normal training rows."""
    train, test = train_test_split(df, test_size=0.2, random_state=seed)
    train, valid = train_test_split(train, test_size=0.2, random_state=seed)
    scaler = StandardScaler().fit(train[train[label] == 0].drop(columns=label))
    return [(scaler.transform(part.drop(columns=label)), part[label].to_numpy()) for part in (train, valid, test)]


def build_autoencoder(width):
    model = keras.Sequential(
        [
            keras.Input((width,)),
            keras.layers.Dense(32, activation="tanh", activity_regularizer=keras.regularizers.l1(1e-3)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(16, activation="tanh"),
            keras.layers.Dense(width),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def reconstruction_error(model, x):
    return ((x - model.predict(x, verbose=0)) ** 2).mean(axis=1)


def best_threshold(y_true, error):
    """The error threshold with the highest F1 score. Flag rows with error >= threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, error)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[f1[:-1].argmax()])
