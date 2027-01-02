import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from suncompass import SunCompass
from suncompass.pretrained_resnet import train_network


@unittest.skipUnless(find_spec("timm"), "requires the dinov3 extra")
class DinoV3Test(unittest.TestCase):
    def test_fine_tune_and_reload(self):
        import timm

        create_model = timm.create_model

        def offline_model(name, pretrained, num_classes):
            # Exercise the actual architecture without downloading weights in CI.
            return create_model(name, pretrained=False, num_classes=num_classes)

        image = np.full((48, 72, 3), 128, dtype=np.uint8)
        with TemporaryDirectory() as tmp, patch("timm.create_model", side_effect=offline_model) as factory:
            root = Path(tmp)
            (root / "train/images").mkdir(parents=True)
            Image.fromarray(image).save(root / "train/images/example.png")
            (root / "train.csv").write_text("image_path,sun_f,sun_l\ntrain/images/example.png,1,0\n")
            model = train_network("cpu", 1, (64, 64), backbone="dinov3_convnext_tiny",
                                  image_folder_path=root, batch_size=1, num_workers=0,
                                  max_steps=1, log_dir=tmp)
            factory.assert_called_once_with("convnext_tiny.dinov3_lvd1689m", pretrained=True, num_classes=0)
            self.assertGreater(model.dinov3.stem[0].weight.grad.abs().sum().item(), 0)
            path = root / "model.pth"
            model.save(path)
            model.eval()
            with torch.no_grad():
                expected = model(image).flatten().numpy()
            self.assertEqual(expected.shape, (2,))
            self.assertTrue((np.abs(expected) <= 1).all())
            compass = SunCompass(weights_path=path, image_size=64, preprocessing="letterbox")
            compass.set_eval()
            factory.assert_called_with("convnext_tiny.dinov3_lvd1689m", pretrained=False, num_classes=0)
            np.testing.assert_allclose(compass.predict(image), expected, atol=1e-5)
