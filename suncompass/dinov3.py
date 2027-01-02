"""Optional DINOv3 feature extractor for letterboxed SunCompass images."""
import torch
from torch import nn

from .sky import output_values
from .preprocessing import Letterbox

MODEL_ID = "convnext_tiny.dinov3_lvd1689m"


class DinoV3Regression(nn.Module):
    def __init__(self, image_size, *, pretrained=True, sky=None):
        super().__init__()
        if image_size < 32:
            raise ValueError("ConvNeXt requires image_size >= 32")
        try:
            import timm
        except ImportError as exc:
            raise ImportError("Install the DINOv3 extra with pip install '.[dinov3]'") from exc

        self.preprocess = Letterbox(image_size)
        self.dinov3 = timm.create_model(MODEL_ID, pretrained=pretrained, num_classes=0)
        self.dropout = nn.Dropout(0.2)
        self.sky = sky
        self.fc_end = nn.Linear(self.dinov3.num_features, sky.size if sky is not None else 2)

    def forward(self, x, preprocessed=False, *, return_logits=False):
        if not preprocessed:
            x = self.preprocess(x).unsqueeze(0)
        features = self.dinov3(x.to(self.fc_end.weight.device))
        return output_values(self.fc_end(self.dropout(features)), self.sky, return_logits)

    def save(self, filename):
        torch.save(self.state_dict(), filename)
