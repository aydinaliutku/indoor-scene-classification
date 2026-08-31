from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers


def build_datasets(dataset_dir: Path, image_size: tuple[int, int], batch_size: int, seed: int):
    common = dict(
        directory=str(dataset_dir),
        validation_split=0.2,
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )
    train_ds = keras.utils.image_dataset_from_directory(subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(subset="validation", **common)
    class_names = train_ds.class_names

    train_ds = train_ds.ignore_errors()
    val_ds = val_ds.ignore_errors()

    augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=autotune)
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    return train_ds, val_ds, class_names


def build_cnn(input_shape: tuple[int, int, int], num_classes: int, dropout: float) -> keras.Model:
    return keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="custom_cnn",
    )


def build_vgg16(input_shape: tuple[int, int, int], num_classes: int, dropout: float, fine_tune: str) -> keras.Model:
    base = keras.applications.VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
    base.trainable = True
    if fine_tune == "none":
        for layer in base.layers:
            layer.trainable = False
    elif fine_tune == "block4_5":
        for layer in base.layers:
            layer.trainable = layer.name.startswith("block4") or layer.name.startswith("block5")
    else:
        raise ValueError(f"Unknown fine-tune mode: {fine_tune}")

    inputs = keras.Input(shape=input_shape)
    x = keras.applications.vgg16.preprocess_input(inputs)
    x = base(x, training=fine_tune != "none")
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=f"vgg16_{fine_tune}")


def plot_history(history: keras.callbacks.History, output_dir: Path) -> None:
    epochs = np.arange(1, len(history.history["loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["loss"], label="train")
    plt.plot(epochs, history.history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["accuracy"], label="train")
    plt.plot(epochs, history.history["val_accuracy"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and validation accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy.png", dpi=160)
    plt.close()


def evaluate(model: keras.Model, val_ds, class_names: list[str], output_dir: Path) -> dict:
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in val_ds:
        probabilities = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probabilities, axis=1).tolist())

    labels = list(range(len(class_names)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.save(output_dir / "confusion_matrix.npy", cm)
    (output_dir / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train indoor-scene classifiers")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["cnn", "vgg16"], default="cnn")
    parser.add_argument("--fine-tune", choices=["none", "block4_5"], default="none")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    image_size = (args.image_size, args.image_size)
    train_ds, val_ds, class_names = build_datasets(args.dataset_dir, image_size, args.batch_size, args.seed)
    input_shape = (*image_size, 3)

    if args.model == "cnn":
        model = build_cnn(input_shape, len(class_names), args.dropout)
        default_lr = 1e-3
        run_name = "cnn"
    else:
        model = build_vgg16(input_shape, len(class_names), args.dropout, args.fine_tune)
        default_lr = 1e-4 if args.fine_tune == "none" else 1e-5
        run_name = f"vgg16_{args.fine_tune}"

    learning_rate = args.learning_rate if args.learning_rate is not None else default_lr
    output_dir = args.output_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(output_dir / "best.keras", monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    model.save(output_dir / "final.keras")
    plot_history(history, output_dir)
    report = evaluate(model, val_ds, class_names, output_dir)

    summary = {
        "model": args.model,
        "fine_tune": args.fine_tune if args.model == "vgg16" else None,
        "classes": len(class_names),
        "learning_rate": learning_rate,
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
