"""Train and score every model.

    python train.py --quick      small test run, a few minutes
    python train.py              the real thing

Scores go in results/. A model that already has a score is skipped, so if a run stops halfway,
run it again and it carries on. Use --redo to start over.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from tensorflow import keras

import data
import models

RUNS = ["random_forest", "cnn", "lstm", "cnn_lstm",
        "cnn_encoded", "lstm_encoded", "cnn_lstm_encoded"]


def score(true, predicted, labels):
    normal = labels.index(data.NORMAL)
    attack = true != normal
    numbers = range(len(labels))
    precision, recall, f1, rows = precision_recall_fscore_support(
        true, predicted, labels=numbers, average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(true, predicted),
        # Average over labels, so rare attacks count as much as normal traffic
        "macro_f1": f1_score(true, predicted, labels=numbers, average="macro", zero_division=0),
        "attacks_caught": float((predicted[attack] != normal).mean()),
        "false_alarms": float((predicted[~attack] != normal).mean()),
        "per_label": {name: {"precision": float(p), "recall": float(r), "f1": float(f),
                             "rows": int(n)}
                      for name, p, r, f, n in zip(labels, precision, recall, f1, rows)},
        "confusion": confusion_matrix(true, predicted, labels=numbers).tolist(),
    }


def train_encoder(x_train, x_val, epochs):
    full, encoder = models.autoencoder(x_train.shape[1])
    full.compile("adam", "mse")
    full.fit(x_train, x_train, validation_data=(x_val, x_val), epochs=epochs, batch_size=512,
             verbose=2, callbacks=[keras.callbacks.EarlyStopping(patience=3,
                                                                 restore_best_weights=True)])
    return encoder


def train_network(name, x_train, y_train, x_val, y_val, labels, epochs):
    model = models.NETWORKS[name](x_train.shape[1], labels)
    model.compile("adam", "categorical_crossentropy",
                  metrics=["accuracy", keras.metrics.F1Score(average="macro", name="f1")])
    watch = {"monitor": "val_f1", "mode": "max"}
    model.fit(
        x_train[..., None], keras.utils.to_categorical(y_train, labels),
        validation_data=(x_val[..., None], keras.utils.to_categorical(y_val, labels)),
        epochs=epochs, batch_size=512, validation_batch_size=8192, verbose=2,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, **watch),
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, **watch),
        ])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small test run")
    parser.add_argument("--redo", action="store_true", help="train again even if there's a score")
    parser.add_argument("--csv", help="use this file instead of downloading")
    args = parser.parse_args()

    folder = Path("results/quick" if args.quick else "results")
    folder.mkdir(parents=True, exist_ok=True)
    epochs = 2 if args.quick else 40
    keras.utils.set_random_seed(data.SEED)

    df = data.load(args.csv or data.download())
    if args.quick:
        df = data.sample(df)
    train, val, test = data.split(df)
    labels = sorted(df["Label"].unique())
    y_train, y_val, y_test = (part["Label"].map(labels.index).to_numpy()
                              for part in (train, val, test))

    prep = data.Preprocessor().fit(train)
    x_train, x_val, x_test = map(prep.transform, (train, val, test))
    x_train, y_train = data.balance(x_train, y_train)
    print(f"{len(prep.columns)} columns, {len(x_train):,} training rows, "
          f"{len(x_val):,} validation rows, {len(x_test):,} test rows")
    (folder / "data.json").write_text(json.dumps({
        "labels": labels, "columns": prep.columns,
        "rows": {"after_cleaning": len(df), "train_balanced": len(x_train),
                 "validation": len(x_val), "test": len(x_test)},
        "label_counts": df["Label"].value_counts().to_dict(),
    }, indent=2))

    encoded = None
    for run in RUNS:
        file = folder / f"{run}.json"
        if file.exists() and not args.redo:
            print(f"{run}: already done, skipping")
            continue
        print(f"\n=== {run} ===")
        keras.utils.set_random_seed(data.SEED)
        start = time.time()

        if run == "random_forest":
            model = models.random_forest(data.SEED).fit(x_train, y_train)
            seconds = time.time() - start
            guess_val, guess_test = model.predict(x_val), model.predict(x_test)
        else:
            inputs = (x_train, x_val, x_test)
            if run.endswith("_encoded"):
                if encoded is None:
                    encoder = train_encoder(x_train, x_val, epochs)
                    encoded = [encoder.predict(x, batch_size=8192, verbose=0) for x in inputs]
                inputs = encoded
                start = time.time()
            model = train_network(run.removesuffix("_encoded"), inputs[0], y_train,
                                  inputs[1], y_val, len(labels), epochs)
            seconds = time.time() - start
            guess_val, guess_test = (
                model.predict(x[..., None], batch_size=8192, verbose=0).argmax(1)
                for x in inputs[1:])

        # Pick between models with "validation". "test" is only for the final numbers.
        file.write_text(json.dumps({
            "train_seconds": round(seconds),
            "validation": score(y_val, guess_val, labels),
            "test": score(y_test, guess_test, labels),
        }, indent=2))
        print(f"{run}: finished in {seconds:.0f}s")

    print(f"\n{'validation scores':<20}{'macro F1':>10}{'accuracy':>10}{'caught':>10}{'false alarms':>14}")
    for run in RUNS:
        s = json.loads((folder / f"{run}.json").read_text())["validation"]
        print(f"{run:<20}{s['macro_f1']:>10.3f}{s['accuracy']:>10.3f}"
              f"{s['attacks_caught']:>10.1%}{s['false_alarms']:>14.2%}")


if __name__ == "__main__":
    main()
