import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from suncompass import SunCompass
from suncompass.data_loading import RegressionTaskData


class MirrorTests(unittest.TestCase):
    def test_training_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "test"):
                path = root / split / "camera" / "a.png"
                path.parent.mkdir(parents=True)
                pixels = np.zeros((32, 32, 3), dtype=np.uint8)
                pixels[:, :16] = 255
                Image.fromarray(pixels).save(path)
                (root / f"{split}.csv").write_text(
                    f"image_path,sun_f,sun_l\n{split}/camera/a.png,0.5,0.25\n")
            for augment in (True, False):
                data = RegressionTaskData(image_folder_path=root, num_workers=0,
                    preprocessing="letterbox", resize_size=32, augment=augment,
                    horizontal_flip_probability=1)
                for _ in range(2):
                    image, label = data.trainloader.dataset[0]
                    self.assertEqual(bool(image[:, :, 0].mean() < image[:, :, -1].mean()), augment)
                    np.testing.assert_equal(label, [0.5, -0.25 if augment else 0.25])
                image, label = data.testloader.dataset[0]
                self.assertGreater(image[:, :, 0].mean(), image[:, :, -1].mean())
                np.testing.assert_equal(label, [0.5, 0.25])

    def test_invalid_probability(self):
        for p in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                RegressionTaskData(horizontal_flip_probability=p)


class ScanTests(unittest.TestCase):
    def test_matches_individual_crops(self):
        calls = []

        class Probe(torch.nn.Module):
            def forward(self, x):
                calls.append((len(x), torch.is_grad_enabled()))
                return x[:, :2, 0, 0]

        compass = SunCompass()
        compass._model = Probe()
        compass.device = torch.device("cpu")
        compass.set_eval()
        image = np.zeros((301, 380, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(380, dtype=np.uint8)
        expected = np.median([compass.predict(image[:300, x:x+300])
                              for x in range(0, 80, 20)], axis=0)
        calls.clear()
        np.testing.assert_allclose(compass.scan_predict(image, batch_size=3), expected)
        self.assertEqual(calls, [(3, False), (1, False)])
        compass.model.train()
        calls.clear()
        np.testing.assert_allclose(compass.scan_predict(image), expected)
        self.assertEqual(calls, [(1, False)] * 4)

    def test_invalid_scan(self):
        image = np.zeros((301, 301, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            SunCompass().scan_predict(image, batch_size=0)
        with self.assertRaises(ValueError):
            SunCompass().scan_predict(image[:300])
        with self.assertRaises(ValueError):
            SunCompass(preprocessing="letterbox").scan_predict(image)
