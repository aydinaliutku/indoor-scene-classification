import tempfile
import unittest
from pathlib import Path

from src.train import split_images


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
