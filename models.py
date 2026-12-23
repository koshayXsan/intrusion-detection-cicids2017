"""The models being compared. The three neural networks use the same training settings."""
from sklearn.ensemble import RandomForestClassifier
from tensorflow import keras
from tensorflow.keras import layers

ENCODED_SIZE = 5


def random_forest(seed):
    return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)


def _network(size, labels, middle):
    return keras.Sequential([
        layers.Input((size, 1)),
        *middle,
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(labels, activation="softmax"),
    ])


def _conv(filters):
    return [layers.Conv1D(filters, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2)]


def cnn(size, labels):
    return _network(size, labels, [*_conv(32), *_conv(64), layers.Flatten()])


def lstm(size, labels):
    return _network(size, labels, [layers.LSTM(50, return_sequences=True), layers.LSTM(50)])


def cnn_lstm(size, labels):
    return _network(size, labels, [*_conv(32), *_conv(64), layers.LSTM(50)])


NETWORKS = {"cnn": cnn, "lstm": lstm, "cnn_lstm": cnn_lstm}


def autoencoder(size):
    """Learns to squeeze the columns down to a few numbers and rebuild them.

    Returns the full model (to train) and the first half of it (to use).
    """
    inputs = layers.Input((size,))
    x = layers.Dense(32, activation="relu")(inputs)
    encoded = layers.Dense(ENCODED_SIZE)(x)
    x = layers.Dense(32, activation="relu")(encoded)
    # No sigmoid here: scaled values can be negative, and a sigmoid can't produce those.
    outputs = layers.Dense(size)(x)
    return keras.Model(inputs, outputs), keras.Model(inputs, encoded)
