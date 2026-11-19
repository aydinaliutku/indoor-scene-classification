"""Show the top scene predictions for an image using an exported model."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

if __package__:
    from .train import decode_image
else:
    from train import decode_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--classes", type=Path, help="Class order (defaults to classes.json next to the model)")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    try:
        path = args.classes or args.model.with_name("classes.json")
        classes = json.loads(path.read_text(encoding="utf-8"))
        model = keras.models.load_model(args.model, compile=False)
        image = decode_image(str(args.image), model.input_shape[1:3])
        scores = np.asarray(model(image[None, ...], training=False))[0]
        if len(classes) != len(scores):
            raise ValueError("The class mapping does not match the model output")
        for index in np.argsort(-scores)[:args.top_k]:
            print(f"{classes[index]}\t{scores[index]:.1%}")
    except (OSError, ValueError, tf.errors.OpError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
