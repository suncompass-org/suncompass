"""Rectangular probability masses over the daylight hemisphere."""
import json
import math
from pathlib import Path

import torch
from torch import nn


def check_daylight(folder):
    """The two CSV components alone cannot distinguish dusk from night."""
    manifest = Path(folder) / "manifest.json"
    if manifest.exists():
        for image in json.loads(manifest.read_text())["images"]:
            if image["split"] == "train":
                row = image["metadata"]
                if any(float(row.get(key) or 0) < 0 for key in ("sun_u", "solar_elevation_deg")):
                    raise ValueError("sky_heatmap requires daylight training data (negative elevation found)")


class SkyGrid(nn.Module):
    def __init__(self, width=72, height=18, sigma_deg=5.0):
        super().__init__()
        if width < 3 or height < 1 or not math.isfinite(sigma_deg) or sigma_deg <= 0:
            raise ValueError("Expected width >= 3, height >= 1 and finite positive sky sigma")
        self.kappa = math.radians(sigma_deg) ** -2
        self.size = width * height
        # Top row near zenith. Azimuth increases clockwise from forward.
        az = ((torch.arange(width) + .5) / width - .5) * (2 * math.pi)
        el = (1 - (torch.arange(height) + .5) / height) * (math.pi / 2)
        el, az = torch.meshgrid(el, az, indexing="ij")
        rays = torch.stack((el.cos()*az.cos(), -el.cos()*az.sin(), el.sin()), dim=-1)
        # Persist the geometry so bare state dicts identify both grid dimensions.
        self.register_buffer("directions", rays)
        self.register_buffer("log_area", el.cos().flatten().log(), persistent=False)

    @property
    def rays(self):
        return self.directions.view(-1, 3)

    def targets(self, labels):
        """Discretised vMF kernel weighted by cell solid angle."""
        fl = labels.float()
        up = (1 - fl.square().sum(1, keepdim=True)).clamp_min(0).sqrt()
        similarity = torch.cat((fl, up), dim=1) @ self.rays.T
        return (self.kappa * (similarity - 1) + self.log_area).softmax(-1)

    def decode(self, logits):
        return logits.float().softmax(-1) @ self.rays[:, :2]

    def maps(self, probabilities):
        return probabilities.reshape(-1, *self.directions.shape[:2])


def output_values(raw, sky, return_logits):
    if sky is None:
        if return_logits:
            raise ValueError("A sky_heatmap checkpoint is required")
        return 2 * torch.sigmoid(raw) - 1
    return raw if return_logits else sky.decode(raw)
