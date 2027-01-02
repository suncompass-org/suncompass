import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from suncompass import SunCompass
from suncompass.dinov3 import DinoV3Regression
from suncompass.pretrained_resnet import ResNetRegression, train_network
from suncompass.sky import SkyGrid, check_daylight


class SkyTest(unittest.TestCase):
    def test_geometry(self):
        sky = SkyGrid()
        fl = torch.tensor([[-1., 0.], [0., 1.], [0., -1.], [0., 0.], [.3, .4]])
        mass = sky.targets(fl)
        torch.testing.assert_close(mass.sum(1), torch.ones(5))
        maps = sky.maps(mass)
        self.assertEqual(maps.shape, (5, 18, 72))
        self.assertAlmostEqual(maps[0, -1, 0].item(), maps[0, -1, -1].item(), places=5)
        self.assertGreater(maps[0, -1, 0], .1)
        self.assertGreater(maps[1, :, :36].sum(), .99)
        self.assertGreater(maps[2, :, 36:].sum(), .99)
        # The first ring has less area. Density peaks at zenith, mass can peak below it.
        density = maps[3] / sky.log_area.exp().view(18, 72)
        self.assertEqual(density.mean(1).argmax().item(), 0)
        torch.testing.assert_close(sky.decode(mass.log()), fl, atol=.012, rtol=0)

    def test_daylight(self):
        with TemporaryDirectory() as tmp:
            image = dict(split="train", metadata={"sun_u": "-0.1"})
            (Path(tmp) / "manifest.json").write_text(json.dumps(dict(images=[image])))
            with self.assertRaisesRegex(ValueError, "daylight"):
                check_daylight(tmp)

    def test_resnet(self):
        self.check_round_trip("resnet18", ResNetRegression(2, pretrained=False))

    @unittest.skipUnless(find_spec("timm"), "requires the dinov3 extra")
    def test_dino(self):
        self.check_round_trip("dinov3_convnext_tiny", DinoV3Regression(64, pretrained=False))

    def check_round_trip(self, backbone, regression):
        image = np.random.default_rng(8).integers(256, size=(48, 72, 3), dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train/images").mkdir(parents=True)
            Image.fromarray(image).save(root / "train/images/example.png")
            (root / "train.csv").write_text("image_path,sun_f,sun_l\ntrain/images/example.png,0.6,0.4\n")
            regression.save(root / "init.pth")
            model = train_network("cpu", 1, (64, 64), backbone=backbone, weights=root / "init.pth",
                                  image_folder_path=root, batch_size=1, num_workers=0, max_steps=1,
                                  log_dir=tmp, output_representation="sky_heatmap",
                                  sky_width=36, sky_height=9, learning_rate=1e-5)
            self.assertGreater(model.fc_end.weight.grad.abs().sum().item(), 0)
            model.save(root / "sky.pth")
            compass = SunCompass(root / "sky.pth", preprocessing="letterbox", image_size=64)
            compass.set_eval()
            heatmap = compass.predict_heatmap(image)
            self.assertEqual(heatmap.shape, (9, 36))
            self.assertAlmostEqual(heatmap.sum().item(), 1., places=5)
            expected = heatmap.flatten() @ model.sky.rays[:, :2].numpy()
            np.testing.assert_allclose(compass.predict(image), expected, atol=1e-5)
            model.eval()
            with torch.no_grad():
                logits = model(compass.apply_transforms(image), preprocessed=True, return_logits=True)
            np.testing.assert_allclose(heatmap.flatten(), logits.softmax(-1)[0].numpy(), atol=1e-5)
