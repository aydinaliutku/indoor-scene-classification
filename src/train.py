"""Train CNN and VGG16 indoor scene classifiers and evaluate a held-out split."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import shutil
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def decode_image(path, image_size: tuple[int, int]):
    contents = tf.io.read_file(path)
    # The official MIT67 manifests include BMP files named .jpg. Pillow also
    # handles the trailing bytes in these particular BMPs.
    def decode_bmp(data):
        with Image.open(BytesIO(data.numpy())) as source:
            return np.array(source.convert("RGB"))

    image = tf.cond(
        tf.equal(tf.strings.substr(contents, 0, 2), b"BM"),
        lambda: tf.py_function(decode_bmp, [contents], tf.uint8),
        lambda: tf.io.decode_image(contents, channels=3, expand_animations=False),
    )
    image.set_shape([None, None, 3])
    return tf.image.resize(image, image_size)


def read_manifest(path: Path, images: dict[str, tuple[str, int]]) -> list[tuple[str, int]]:
    entries = [
        row.replace("\\", "/").removeprefix("./").removeprefix("Images/")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if (row := line.strip())
    ]
    if not entries or len(set(entries)) != len(entries):
        raise ValueError(f"Expected distinct image paths in {path}")
    for name in entries:
        if name not in images:
            raise ValueError(f"{path} refers to an image missing from the dataset: {name}")
    return [images[name] for name in entries]


def split_images(dataset_dir: Path, seed: int, train_list: Path | None, test_list: Path | None):
    categories = sorted(directory for directory in dataset_dir.iterdir() if directory.is_dir() and not directory.name.startswith("."))
    images = {}
    class_names = []
    for directory in categories:
        paths = [
            path for path in sorted(directory.rglob("*"))
            if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not paths:
            continue
        label = len(class_names)
        class_names.append(directory.name)
        for path in paths:
            images[path.relative_to(dataset_dir).as_posix()] = (str(path.resolve()), label)
    if len(class_names) < 2:
        raise ValueError("The dataset must contain at least two class folders with readable image formats")
    if (train_list is None) != (test_list is None):
        raise ValueError("Supply both --train-list and --test-list to use the official partition")

    if train_list is not None:
        pool = read_manifest(train_list, images)
        test = read_manifest(test_list, images)
        if {path for path, _ in pool} & {path for path, _ in test}:
            raise ValueError("The train and test manifests share at least one image")
    else:
        pool, test = list(images.values()), []
    if len({path for path, _ in pool}) != len(pool) or len({path for path, _ in test}) != len(test):
        raise ValueError("At least one image path occurs multiple times in the split")

    train, validation = train_test_split(
        pool, test_size=0.2, stratify=[label for _, label in pool], random_state=seed,
    )
    expected = set(range(len(class_names)))
    for name, split in (("Training", train), ("Validation", validation), ("Test", test)):
        if split and {label for _, label in split} != expected:
            raise ValueError(f"{name} must contain at least one example from every class")
    return train, validation, test, class_names


def make_dataset(samples, image_size, batch_size, seed, *, training=False):
    paths, labels = zip(*samples)
    dataset = tf.data.Dataset.from_tensor_slices((list(paths), np.array(labels, dtype=np.int32)))
    if training:
        dataset = dataset.shuffle(len(samples), seed=seed)
    dataset = dataset.map(
        lambda path, label: (decode_image(path, image_size), label), num_parallel_calls=tf.data.AUTOTUNE,
    ).batch(batch_size)
    if training:
        augmentation = keras.Sequential([
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.1, seed=seed + 1),
            layers.RandomZoom(0.1, seed=seed + 2),
        ])
        dataset = dataset.map(lambda images, labels: (augmentation(images, training=True), labels))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 4
    return dataset.with_options(options).prefetch(tf.data.AUTOTUNE)


def build_cnn(input_shape: tuple[int, int, int], num_classes: int, dropout: float) -> keras.Model:
    return keras.Sequential([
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
    ], name="custom_cnn")


def build_vgg16(
    input_shape: tuple[int, int, int], num_classes: int, dropout: float, normalize_features: bool = False,
) -> keras.Model:
    base = keras.applications.VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
    base.trainable = False
    inputs = keras.Input(shape=input_shape)
    # VGG16 uses BGR channels and ImageNet channel means. Both operations serialize with the model.
    x = keras.ops.flip(inputs, axis=-1)
    x = layers.Rescaling(1.0, offset=[-103.939, -116.779, -123.68])(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    if normalize_features:
        x = layers.LayerNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="vgg16_indoor")


def unlock_vgg_blocks(model: keras.Model) -> None:
    base = model.get_layer("vgg16")
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith(("block4", "block5"))


def fit_phase(model, train, validation, epochs, learning_rate, checkpoint):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model.fit(
        train, validation_data=validation, epochs=epochs, verbose=2, shuffle=False,
        callbacks=[
            keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5),
        ],
    ).history


def plot_history(histories: list[dict], output_dir: Path) -> None:
    for key in ("loss", "accuracy"):
        figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        for name in (key, f"val_{key}"):
            values = [value for history in histories for value in history[name]]
            axis.plot(range(1, len(values) + 1), values, label="Validation" if name.startswith("val_") else "Training")
        if len(histories) > 1:
            axis.axvline(len(histories[0][key]) + 0.5, linestyle="--", color="0.5", label="Fine-tuning starts")
        axis.set(xlabel="Epoch", ylabel=key.capitalize())
        axis.legend()
        figure.savefig(output_dir / f"{key}.png", dpi=140)
        plt.close(figure)


def evaluate(model, dataset, class_names, output_dir, sample_paths, dataset_dir):
    real, predicted = [], []
    top_indices, top_scores = [], []
    for batch, labels in dataset:
        real.extend(labels.numpy().tolist())
        scores = np.asarray(model(batch, training=False))
        indices = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        predicted.extend(indices[:, 0].tolist())
        top_indices.extend(indices.tolist())
        top_scores.extend(np.take_along_axis(scores, indices, axis=1).tolist())
    ids = list(range(len(class_names)))
    report = classification_report(real, predicted, labels=ids, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(real, predicted, labels=ids)
    np.save(output_dir / "confusion_matrix.npy", cm)
    (output_dir / "classification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Show one representative example of each of the three most frequent confusions.
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    frequent_pairs = sorted(zip(*np.nonzero(errors)), key=lambda pair: -errors[pair])[:3]
    examples = []
    root = dataset_dir.resolve()
    for actual, guess in frequent_pairs:
        index = next(
            index for index, pair in enumerate(zip(real, predicted, strict=True))
            if pair == (actual, guess)
        )
        image_path = Path(sample_paths[index][0])
        examples.append({
            "image": image_path.relative_to(root).as_posix() if image_path.is_relative_to(root) else image_path.name,
            "actual": class_names[actual],
            "errors_for_class_pair": int(errors[actual, guess]),
            "predictions": [
                {"class": class_names[label], "score": score}
                for label, score in zip(top_indices[index], top_scores[index], strict=True)
            ],
        })
    (output_dir / "prediction_examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    size = min(max(len(ids) * 0.25, 5), 13)
    figure, axis = plt.subplots(figsize=(size, size), layout="constrained")
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=axis, cmap="Blues", include_values=len(ids) <= 15, xticks_rotation="vertical",
    )
    if len(ids) > 25:
        axis.tick_params(labelsize=6)
    figure.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(figure)
    return accuracy_score(real, predicted), report


def train(args):
    keras.utils.set_random_seed(args.seed)
    train_paths, validation_paths, test_paths, class_names = split_images(
        args.dataset_dir, args.seed, args.train_list, args.test_list,
    )
    size = (args.image_size, args.image_size)
    training = make_dataset(train_paths, size, args.batch_size, args.seed, training=True)
    validation = make_dataset(validation_paths, size, args.batch_size, args.seed)
    shape = (*size, 3)
    if args.model == "cnn":
        model = build_cnn(shape, len(class_names), args.dropout)
        default_rate = 1e-3
        run_name = "cnn"
    else:
        model = build_vgg16(shape, len(class_names), args.dropout, args.normalize_features)
        default_rate = 1e-4 if args.fine_tune == "none" else 1e-5
        run_name = f"vgg16_{args.fine_tune}"

    output_dir = args.output_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    learning_rate = args.learning_rate or default_rate
    checkpoint = output_dir / "best.keras"
    histories = []
    best_phase = "training"
    fit_started = perf_counter()
    if args.fine_tune == "block4_5":
        warmup = output_dir / "warmup.keras"
        histories.append(fit_phase(model, training, validation, args.warmup_epochs, 1e-4, warmup))
        model = keras.models.load_model(warmup)
        unlock_vgg_blocks(model)
        best_phase = "fine-tuning"
    histories.append(fit_phase(model, training, validation, args.epochs, learning_rate, checkpoint))
    fit_seconds = perf_counter() - fit_started
    if len(histories) > 1 and min(histories[0]["val_loss"]) <= min(histories[1]["val_loss"]):
        shutil.copyfile(warmup, checkpoint)
        best_phase = "warmup"
    model = keras.models.load_model(checkpoint)
    model.save(output_dir / "final.keras")
    (output_dir / "classes.json").write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")
    plot_history(histories, output_dir)

    evaluation_paths = test_paths or validation_paths
    evaluation = make_dataset(test_paths, size, args.batch_size, args.seed) if test_paths else validation
    accuracy, report = evaluate(model, evaluation, class_names, output_dir, evaluation_paths, args.dataset_dir)
    summary = {
        "model": args.model,
        "fine_tune": args.fine_tune if args.model == "vgg16" else None,
        "seed": args.seed,
        "classes": len(class_names),
        "image_size": args.image_size,
        "normalize_features": args.normalize_features,
        "batch_size": args.batch_size,
        "epochs_per_phase": [len(history["loss"]) for history in histories],
        "fit_seconds": round(fit_seconds, 3),
        "training_images": len(train_paths),
        "validation_images": len(validation_paths),
        "test_images": len(test_paths),
        "evaluation_split": "test manifest" if test_paths else "validation",
        "best_phase": best_phase,
        "learning_rate": learning_rate,
        "accuracy": float(accuracy),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    text = json.dumps(summary, indent=2)
    (output_dir / "run_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--train-list", type=Path)
    parser.add_argument("--test-list", type=Path)
    parser.add_argument("--model", choices=["cnn", "vgg16"], default="cnn")
    parser.add_argument("--fine-tune", choices=["none", "block4_5"], default="none")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--normalize-features", action="store_true", help="Apply layer normalization to pooled VGG16 features")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    min_size = 8 if args.model == "cnn" else 32
    if min(args.epochs, args.warmup_epochs, args.batch_size) < 1 or args.image_size < min_size:
        parser.error(f"Use positive epoch and batch counts and an image size of at least {min_size}")
    if args.model != "vgg16" and (args.fine_tune != "none" or args.normalize_features):
        parser.error("--fine-tune and --normalize-features require --model vgg16")
    if not 0 <= args.dropout < 1 or args.seed < 0:
        parser.error("Use a dropout rate in [0, 1) and a nonnegative seed")
    if args.learning_rate is not None and not (np.isfinite(args.learning_rate) and args.learning_rate > 0):
        parser.error("--learning-rate must be positive and finite")
    try:
        train(args)
    except (OSError, ValueError, tf.errors.OpError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
