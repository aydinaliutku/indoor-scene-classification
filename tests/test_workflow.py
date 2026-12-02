import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]


class TrainingWorkflowTests(unittest.TestCase):
    def run_cli(self, *arguments):
        completed = subprocess.run(
            [sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout

    def test_training_export_and_inference_for_all_model_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "Images"
            training, testing = [], []
            rng = np.random.default_rng(42)
            for label, category in enumerate(("lab", "office")):
                (images / category).mkdir(parents=True)
                for index in range(12):
                    image = rng.integers(0, 40, (32, 32, 3), dtype=np.uint8)
                    image[:, :, label] += 180
                    name = f"{category}/{index:02d}.png"
                    tf.io.write_file(str(images / name), tf.io.encode_png(image))
                    (training if index < 10 else testing).append(name)
            train_list, test_list = root / "train.txt", root / "test.txt"
            train_list.write_text("\n".join(training), encoding="utf-8")
            test_list.write_text("\n".join(testing), encoding="utf-8")
            output = root / "outputs"
            image = str(images / testing[0])
            for model, fine_tune in (("cnn", "none"), ("vgg16", "none"), ("vgg16", "block4_5")):
                with self.subTest(model=model, fine_tune=fine_tune):
                    self.run_cli(
                        "src/train.py", "--dataset-dir", str(images), "--train-list", str(train_list),
                        "--test-list", str(test_list), "--output-dir", str(output),
                        "--image-size", "32", "--epochs", "1", "--warmup-epochs", "1", "--batch-size", "4",
                        "--model", model, "--fine-tune", fine_tune,
                        *(["--normalize-features"] if model == "vgg16" else []),
                    )
                    run_name = "cnn" if model == "cnn" else f"vgg16_{fine_tune}"
                    run = output / run_name
                    metrics = json.loads((run / "run_summary.json").read_text())
                    self.assertEqual(metrics["evaluation_split"], "test manifest")
                    self.assertGreaterEqual(metrics["fit_seconds"], 0)
                    self.assertIsInstance(json.loads((run / "prediction_examples.json").read_text()), list)
                    self.assertEqual(
                        [metrics[key] for key in ("training_images", "validation_images", "test_images")], [16, 4, 4],
                    )
                    for command in (["src/predict.py"], ["-m", "src.predict"]):
                        predicted = self.run_cli(*command, "--model", str(run / "final.keras"), "--image", image)
                        self.assertIn("lab", predicted)
                        self.assertIn("office", predicted)
