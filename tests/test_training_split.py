import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.train import decode_image, split_images


class TrainingSplitTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.images = self.root / "Images"
        self.train_list = self.root / "TrainImages.txt"
        self.test_list = self.root / "TestImages.txt"
        train, test = [], []
        for category in ("office", "lab"):
            (self.images / category).mkdir(parents=True)
            for i in range(12):
                name = f"{category}/{i}.jpg"
                (self.images / name).touch()
                (train if i < 10 else test).append(f"Images/{name}")
        self.train_list.write_text("\n".join(train), encoding="utf-8")
        self.test_list.write_text("\n".join(test), encoding="utf-8")

    def test_manifest_split_keeps_test_paths_out_of_both_training_splits(self):
        train, validation, test, classes = split_images(self.images, 42, self.train_list, self.test_list)
        self.assertEqual([len(train), len(validation), len(test)], [16, 4, 4])
        self.assertEqual(classes, ["lab", "office"])
        self.assertTrue(set(train + validation).isdisjoint(test))

    def test_overlapping_manifests_are_rejected(self):
        self.test_list.write_text("office/0.jpg\nlab/0.jpg\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "share at least one image"):
            split_images(self.images, 42, self.train_list, self.test_list)

    def test_decodes_bmp_with_jpg_extension_and_trailing_bytes(self):
        path = self.root / "labeled-as-jpg.jpg"
        Image.new("RGB", (12, 10), (50, 100, 150)).save(path, format="BMP")
        with path.open("ab") as handle:
            handle.write(b"\x00\x00")
        image = decode_image(str(path), (8, 8)).numpy()
        self.assertEqual(image.shape, (8, 8, 3))
        self.assertEqual(image[0, 0].tolist(), [50, 100, 150])
