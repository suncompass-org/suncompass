import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from typing import Tuple
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from .sky import SkyGrid, check_daylight, output_values
from .preprocessing import MEAN, STD
from .dinov3 import DinoV3Regression
from .data_loading import RegressionTaskData
from .preprocessing import IMAGE_SIZE, Letterbox


def calculate_angles_between_sun_vectors(sun_f_a: float, sun_l_a: float, sun_f_b: float, sun_l_b: float) -> float:
    """
    This function calculates the angle between two sun vectors
    """
    norm_a = np.sqrt(sun_f_a*sun_f_a + sun_l_a*sun_l_a  + 1e-6) 
    norm_b = np.sqrt(sun_f_b*sun_f_b + sun_l_b*sun_l_b + 1e-6)
    dot_prod = sun_f_a*sun_f_b/(norm_a*norm_b) + sun_l_a*sun_l_b/(norm_a*norm_b)
    return np.rad2deg(np.arccos(dot_prod))


class ResNetRegression(nn.Module):
    """
    This class defines a regression model based on a pre-trained ResNet model.
    """
    def __init__(self, output_size: int = 3, input_size: Tuple[int, int] = (224, 224), fine_tune: bool = True, preprocessing="legacy", *, sky=None, pretrained=True):
        super(ResNetRegression, self).__init__()
        # Load a pre-trained ResNet model
        weights=models.ResNet18_Weights.IMAGENET1K_V1
        self.resnet = models.resnet18(weights=weights if pretrained else None)
        
        # Freeze the layers except the last 3
        if fine_tune:
            for param in self.resnet.parameters():
                param.requires_grad = False
            for param in self.resnet.layer4.parameters():
                param.requires_grad = True
            for param in self.resnet.layer3.parameters():
                param.requires_grad = True
            for param in self.resnet.layer2.parameters():
                param.requires_grad = False
            for param in self.resnet.layer1.parameters():
                param.requires_grad = False

        for param in self.resnet.fc.parameters():
            param.requires_grad = True

        # Optionally, add a dropout layer
        self.dropout = nn.Dropout(0.2)
        
        # Replace the last fully connected layer to output the desired number of regression values
        num_ftrs = self.resnet.fc.out_features
        self.sky = sky
        self.fc_end = nn.Linear(num_ftrs, sky.size if sky is not None else output_size)

        # Store the input size for resizing
        if len(input_size) != 2 or input_size[0] != input_size[1] or input_size[0] < 1:
            raise ValueError("Expected positive square input_size")
        if preprocessing not in ("letterbox", "legacy"):
            raise ValueError("Unknown preprocessing mode")
        self.input_size = tuple(input_size)
        self.preprocessing = preprocessing
        
        # Define a resize transform
        self.preprocess_transform = weights.transforms() if preprocessing == "legacy" else Letterbox(input_size[0])

    def preprocess(self, img):
        """
        Preprocess the input image tensor to the required format.
        """
        img = self.preprocess_transform(img)
        return img

    def forward(self, x, preprocessed=False, *, return_logits=False):
        """
        Passes the data through the ResNet model.
        If preprocessed=True, x is assumed to be already normalized and ready for inference.
        Otherwise, apply the standard preprocessing (resize and normalization).
        """
        if not preprocessed:
            # Resize the input image
            x = torch.stack([self.preprocess(img) for img in x])

        x = x.to(next(self.parameters()).device)  # Ensure the input is on the same device as the model parameters
        x = self.resnet(x)

        x = self.dropout(x)
        x = nn.functional.relu(x)
        return output_values(self.fc_end(x), self.sky, return_logits)

    def save(self, filename: str):
        torch.save(self.state_dict(), filename)

    @staticmethod
    def load(filename: str, output_size: int = 2, input_size: Tuple[int, int] = (224, 224), fine_tune: bool = True, preprocessing="legacy"):
        state = torch.load(filename, map_location="cpu", weights_only=True)
        sky = None
        if "sky.directions" in state:
            if preprocessing != "letterbox" or output_size != 2:
                raise ValueError("Sky checkpoints require letterbox preprocessing and two decoded outputs")
            height, width, _ = state["sky.directions"].shape
            sky = SkyGrid(width, height)
        if any(key.startswith("dinov3.") for key in state):
            if preprocessing != "letterbox" or output_size != 2 or input_size[0] != input_size[1]:
                raise ValueError("DINOv3 checkpoints require square letterbox preprocessing and two outputs")
            model = DinoV3Regression(input_size[0], pretrained=False, sky=sky)
        else:
            model = ResNetRegression(output_size=output_size, input_size=input_size,
                                     fine_tune=fine_tune, preprocessing=preprocessing, sky=sky, pretrained=False)
        model.load_state_dict(state)
        return model


def train_network(device, n_epochs=10, image_size=(IMAGE_SIZE, IMAGE_SIZE), *,
                  image_folder_path="example_dataset", batch_size=32, num_workers=4,
                  amp=True, seed=0, max_steps=None, weights=None, learning_rate=.001,
                  log_dir=None, backbone="resnet18", output_representation="regression",
                  sky_width=72, sky_height=18, sky_sigma_deg=5.0, horizontal_flip_probability=0.0):
    """Train on shared, once-normalized letterboxes and forward/left targets."""
    import random
    device = torch.device(device)
    if n_epochs < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("Epoch and step counts must be positive")
    if image_size[0] != image_size[1]:
        raise ValueError("Image size must be square")
    sky = None
    if output_representation == "sky_heatmap":
        sky = SkyGrid(sky_width, sky_height, sky_sigma_deg)
        check_daylight(image_folder_path)
    elif output_representation != "regression":
        raise ValueError(f"Unknown output representation: {output_representation}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    regression_task = RegressionTaskData(image_folder_path=image_folder_path,
        resize_size=image_size[0], batch_size=batch_size, num_workers=num_workers, seed=seed,
        preprocessing="letterbox", horizontal_flip_probability=horizontal_flip_probability)
    if backbone == "dinov3_convnext_tiny":
        model = DinoV3Regression(image_size[0], pretrained=weights is None, sky=sky)
    elif backbone == "resnet18":
        model = ResNetRegression(output_size=2, input_size=image_size, fine_tune=True, preprocessing="letterbox",
                                 sky=sky, pretrained=weights is None)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if sky is not None and "sky.directions" not in state:
            # Warm start from regression, retaining the newly initialised head.
            if state["fc_end.weight"].shape[0] != 2:
                raise ValueError("Expected a two-output regression checkpoint")
            state.update({k: v for k, v in model.state_dict().items()
                          if k.startswith(("sky.", "fc_end."))})
        model.load_state_dict(state)
    model.to(device).train()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=use_amp)
    writer = SummaryWriter(log_dir=log_dir)
    steps = 0
    try:
        for epoch in range(n_epochs):
            for inputs, targets in regression_task.trainloader:
                if targets.ndim != 2 or targets.shape[1] != 2:
                    raise ValueError("Expected [N,2] sun_f,sun_l targets")
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    # Loader already letterboxed and normalized; never process twice.
                    outputs = (model(inputs, preprocessed=True) if sky is None
                               else model(inputs, preprocessed=True, return_logits=True))
                # Keep angular distances and soft targets in float32 even under AMP.
                labels = targets if sky is None else sky.targets(targets)
                loss = (nn.functional.mse_loss(outputs.float(), labels) if sky is None
                        else nn.functional.cross_entropy(outputs.float(), labels))
                if outputs.shape != labels.shape or not torch.isfinite(loss):
                    raise RuntimeError("Invalid/non-finite training output or loss")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                steps += 1
                writer.add_scalar("Train Loss", loss.item(), steps)
                if sky is not None and (steps == 1 or steps % 100 == 0):
                    rgb = inputs[0].detach().cpu() * torch.tensor(STD)[:, None, None]
                    writer.add_image("Sky/input", (rgb + torch.tensor(MEAN)[:, None, None]).clamp(0, 1), steps)
                    for name, values in (("target", labels[0]), ("prediction", outputs[0].detach().float().softmax(0))):
                        writer.add_image("Sky/" + name, sky.maps(values / values.max()), steps)
                if steps % 10 == 0 or steps == 1:
                    print(f"epoch={epoch+1} step={steps} loss={loss.item():.6f}", flush=True)
                if max_steps is not None and steps >= max_steps:
                    return model
    finally:
        writer.close()
    return model


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    from .amos import verify_export
    from .preprocessing import contract
    parser = argparse.ArgumentParser(description="Train SunCompass on a verified AMOS export")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", choices=("resnet18", "dinov3_convnext_tiny"),
                        default="resnet18", help="Pretrained encoder to fine-tune")
    parser.add_argument("--output-representation", choices=("regression", "sky_heatmap"), default="regression")
    parser.add_argument("--sky-width", type=int, default=72)
    parser.add_argument("--sky-height", type=int, default=18)
    parser.add_argument("--sky-sigma-deg", type=float, default=5.0)
    parser.add_argument("--weights", type=Path, help="Optional initial SunCompass state dictionary")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="Square letterbox size in pixels")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, help="Bounded pipeline smoke run")
    parser.add_argument("--horizontal-flip-probability", type=float, default=0.0,
                        help="Training only. Mirror images and negate sun_l with this probability [0, 1].")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.horizontal_flip_probability <= 1:
        parser.error("--horizontal-flip-probability must be between 0 and 1")
    if args.image_size < 1:
        parser.error("--image-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    metadata_path = args.output.with_suffix(args.output.suffix + ".json")
    if args.output.exists() or metadata_path.exists():
        parser.error("Checkpoint output already exists; choose a new run path")
    receipt = verify_export(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = train_network(args.device, args.epochs, image_size=(args.image_size, args.image_size),
        horizontal_flip_probability=args.horizontal_flip_probability,
        image_folder_path=args.data, backbone=args.backbone,
        output_representation=args.output_representation, sky_width=args.sky_width,
        sky_height=args.sky_height, sky_sigma_deg=args.sky_sigma_deg,
        batch_size=args.batch_size, num_workers=args.num_workers, amp=not args.no_amp,
        seed=args.seed, max_steps=args.max_steps, weights=args.weights,
        learning_rate=args.learning_rate, log_dir=str(args.output.parent / (args.output.stem + "-tensorboard")))
    model.save(str(args.output))
    metadata = dict(preprocessing=contract(args.image_size), target_order=["sun_f", "sun_l"],
        dataset_import_fingerprint=receipt["import_fingerprint"],
        checkpoint_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        config={key: str(value) if isinstance(value, Path) else value for key,value in vars(args).items()})
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
