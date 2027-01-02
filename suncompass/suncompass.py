from itertools import islice
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from .draw_arrow import draw_all_on_image_fl
from .pretrained_resnet import ResNetRegression
from .data_loading import get_transforms, DEFAULT_CENTRE_CROP_SIZE
from .preprocessing import IMAGE_SIZE, Letterbox


class SunCompass:
    """
    This is the main class for the suncompass package. It loads the pretrained model and
    can be used to predict the direction of the sun from an image.
    """
    def __init__(self, weights_path=None, *, image_size=IMAGE_SIZE, preprocessing="legacy"):
        if preprocessing not in ("letterbox", "legacy"):
            raise ValueError("Unknown preprocessing mode")
        self.image_size = Letterbox(image_size).size
        self.preprocessing = preprocessing
        self.weights_path = weights_path
        self._model = None
        self._transforms = None

    @property
    def model(self):
        if self._model is None:
            self.load_model()
        return self._model
    
    @property
    def transforms(self):
        if self._transforms is None:
            _, self._transforms = get_transforms(False, DEFAULT_CENTRE_CROP_SIZE,
                224 if self.preprocessing == "legacy" else self.image_size,
                preprocessing=self.preprocessing)
        return self._transforms

    def load_model(self):
        """
        Load the pretrained model.
        """
        print("SunCompass: Loading model...")
        this_dir = Path(__file__).parent
        model_name = self.weights_path or f"{this_dir}/3_224_224_resnet_baseline_5_all.pth"
        model = ResNetRegression.load(model_name, preprocessing=self.preprocessing,
            input_size=(224, 224) if self.preprocessing == "legacy" else (self.image_size, self.image_size))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f'SunCompass:  model using device: {device}')
        model.to(device)
        self.device = device
        self._model = model

    def set_eval(self, dropout: bool = False):
        """
        Set the model to evaluation mode.
        """
        self.model.eval()
        if dropout:
            self.enable_dropout()
        else:
            self.disable_dropout()

    def enable_dropout(self):
        """
        Enable dropout for uncertainty estimation.
        """
        def enable_dropout(mod: nn.Module):
            if isinstance(mod, nn.Dropout):
                mod.train()
        self.model.apply(enable_dropout)
    
    def disable_dropout(self):
        """
        Disable dropout for deterministic predictions.
        """
        def disable_dropout(mod: nn.Module):
            if isinstance(mod, nn.Dropout):
                mod.eval()
        self.model.apply(disable_dropout)

    def predict(self, image: np.ndarray):
        """
        Predict the direction of the sun from an image.
        """
        if self.model is None:
            self.load_model()
        image_transformed = self.apply_transforms(image)
        if self.preprocessing == "legacy":
            outputs = self.model(image_transformed.to(self.device))
        else:
            outputs = self.model(image_transformed.to(self.device), preprocessed=True)
        outputs_np = outputs.detach().cpu().numpy().flatten()
        return outputs_np
    
    @torch.inference_mode()
    def predict_heatmap(self, image: np.ndarray):
        """Joint probability mass [height, width], zenith first and forward centred."""
        model = self.model
        if model.sky is None:
            raise ValueError("A sky_heatmap checkpoint is required")
        x = self.apply_transforms(image).to(self.device)
        logits = model(x, preprocessed=True, return_logits=True)
        return model.sky.maps(logits.float().softmax(-1))[0].cpu().numpy()

    @torch.no_grad()
    def scan_predict(self, image: np.ndarray, *, batch_size: int = 32):
        """Median over historical crops. Call set_eval() to enable batched inference."""
        if self.preprocessing != "legacy":
            raise ValueError("Historical scan requires SunCompass(preprocessing='legacy')")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        size = DEFAULT_CENTRE_CROP_SIZE
        height, width = image.shape[:2]
        if min(height, width) <= size:
            raise ValueError(f"Historical scan requires both dimensions larger than {size}")
        crops = (
            self.apply_transforms(image[y:y+size, x:x+size])
            for x in range(0, width - size, 20)
            for y in range(0, height - size, 20)
        )
        model = self.model
        # Preserve per-crop BatchNorm statistics outside evaluation mode.
        if model.training:
            batch_size = 1
        predictions = []
        while batch := list(islice(crops, batch_size)):
            predictions.append(model(torch.cat(batch).to(self.device)))
        # NumPy averages both central values for an even number of crops.
        return np.median(torch.cat(predictions).cpu().numpy(), axis=0)

    def apply_transforms(self, image: np.ndarray):
        # first make it a PIL image
        image_pil = Image.fromarray(image)
        image_torch = self.transforms(image_pil)
        image_torch = image_torch.unsqueeze(0)
        return image_torch

    def apply_letterbox_transforms(self, image: np.ndarray):
        """Full-image RGB letterbox, normalized once; legacy experiments use 224."""
        size = 224 if self.preprocessing == "legacy" else self.image_size
        return Letterbox(size)(image).unsqueeze(0)

    def letterbox_predict(self, image: np.ndarray):
        """
        Predict using full-field-of-view letterbox inference.
        """
        if self.model is None:
            self.load_model()

        # Apply letterbox transforms
        image_torch = self.apply_letterbox_transforms(image)

        # Run model with preprocessed=True to skip internal transforms
        outputs = self.model(image_torch.to(self.device), preprocessed=True)
        outputs_np = outputs.detach().cpu().numpy().flatten()
        return outputs_np

    def apply_single_max_transforms(self, image: np.ndarray):
        """
        Single Crop Max transform: largest centered square crop of side min(width,height),
        origin floor((width-side)/2), floor((height-side)/2); crop BEFORE resizing with Pillow bilinear to 224x224.
        Convert RGB uint8 to float32 tensor [0,1] and apply ImageNet normalization exactly once.
        """
        # Convert to PIL
        pil_img = Image.fromarray(image)

        # Compute largest centered square crop
        orig_w, orig_h = pil_img.size
        side = min(orig_w, orig_h)
        left = (orig_w - side) // 2
        top = (orig_h - side) // 2
        right = left + side
        bottom = top + side

        # Crop to centered square
        cropped = pil_img.crop((left, top, right, bottom))

        # Resize to 224x224 with bilinear
        resized = cropped.resize((224, 224), Image.Resampling.BILINEAR)

        # Convert to tensor [0,1] and normalize
        tensor = torch.from_numpy(np.array(resized)).float().permute(2, 0, 1) / 255.0

        # Apply ImageNet normalization exactly once
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std

        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        return tensor

    def single_max_predict(self, image: np.ndarray):
        """
        Predict using single-max inference: largest centered square crop, then resize to 224x224.
        """
        if self.model is None:
            self.load_model()

        # Apply single-max transforms
        image_torch = self.apply_single_max_transforms(image)

        # Run model with preprocessed=True to skip internal transforms
        outputs = self.model(image_torch.to(self.device), preprocessed=True)
        outputs_np = outputs.detach().cpu().numpy().flatten()
        return outputs_np

    def __call__(self, image):
        return self.predict(image)
    
    def __repr__(self):
        return f"SunCompass(model={self.model})"
    
    def __str__(self):
        return repr(self)
    
    def predict_and_draw(self, image: np.ndarray):
        """
        Predict the direction of the sun from an image and draw the sun compass on the image.
        """
        w = image.shape[1]
        h = image.shape[0]
        K = np.array(
            [
                [w, 0.0, w//2],
                [0.0, w, h//2],
                [0.0, 0.0, 1.0]
            ]
        )
        res = self.scan_predict(image)
        f_m = res[0]
        l_m = res[1]
        theta_rad = np.arctan2(l_m, f_m)
        img_with_suncompass = draw_all_on_image_fl(image, K, f_m, l_m)
        return img_with_suncompass, theta_rad
    
    def get_input_image(self, image: np.ndarray):
        """
        Get the input image to the model.
        """
        return self.apply_transforms(image).cpu().squeeze().permute(1, 2, 0).numpy()
