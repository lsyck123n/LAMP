"""Generate Grad-CAM visualizations for LAMP retrieval features."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from config import cfg
from data.datasets.make_dataloader_text import make_dataloader
from modeling import make_model
from utils.logger import setup_logger


MODALITY_KEYS = {
    "rgb": "RGB",
    "nir": "NI",
    "tir": "TI",
}
TEXT_KEYS = {
    "RGB": "rgb_text",
    "NI": "ni_text",
    "TI": "ti_text",
}


class LAMPBackboneWrapper(nn.Module):
    """Expose one modality-specific LAMP backbone pass to Grad-CAM."""

    def __init__(self, model, text, cam_label, view_label, modality):
        super().__init__()
        self.model = model
        self.text = text
        self.cam_label = cam_label
        self.view_label = view_label
        self.modality = modality

    def forward(self, modality_tensor):
        if self.model.isText:
            output = self.model.BACKBONE(
                modality_tensor,
                text=self.text[TEXT_KEYS[self.modality]],
                cam_label=self.cam_label,
                view_label=self.view_label,
            )
        else:
            output = self.model.BACKBONE(
                modality_tensor,
                cam_label=self.cam_label,
                view_label=self.view_label,
            )
        return output[1]


class BackboneGradCAM:
    """Minimal Grad-CAM implementation for a transformer backbone layer."""

    def __init__(self, model, target_layer, reshape_transform):
        self.model = model
        self.reshape_transform = reshape_transform
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._capture_activation)

    def _capture_activation(self, _, __, output):
        if not torch.is_tensor(output):
            raise TypeError("Grad-CAM target layer must return a tensor")
        self.activations = output
        output.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient):
        self.gradients = gradient

    def __call__(self, input_tensor):
        self.model.zero_grad(set_to_none=True)
        features = self.model(input_tensor)
        features.max(dim=1).values.sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Failed to capture Grad-CAM activations or gradients")

        activations = self.reshape_transform(self.activations)
        gradients = self.reshape_transform(self.gradients)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cams = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cams = F.interpolate(
            cams,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        cams = cams - cams.flatten(1).min(dim=1).values[:, None, None]
        maxima = cams.flatten(1).max(dim=1).values.clamp_min(1e-12)
        cams = cams / maxima[:, None, None]
        return cams.detach().cpu().numpy()

    def release(self):
        self.handle.remove()


def overlay_cam(image, grayscale_cam):
    heatmap = cv2.applyColorMap(
        np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255.0
    overlay = heatmap + image
    overlay = overlay / max(float(overlay.max()), 1e-12)
    return np.uint8(255 * overlay)


def make_reshape_transform(input_size, stride_size):
    """Create the CLIP token-to-feature-map reshape used by Grad-CAM."""
    grid_height = input_size[0] // stride_size[0]
    grid_width = input_size[1] // stride_size[1]
    expected_tokens = grid_height * grid_width + 1

    def reshape_transform(tensor):
        if tensor.ndim != 3:
            raise ValueError(
                "Expected a 3-D transformer activation, got {}".format(
                    tuple(tensor.shape)
                )
            )
        if tensor.shape[0] == expected_tokens:
            tensor = tensor.permute(1, 0, 2)
        elif tensor.shape[1] != expected_tokens:
            raise ValueError(
                "Expected {} tokens for input {} and stride {}, got {}".format(
                    expected_tokens,
                    tuple(input_size),
                    tuple(stride_size),
                    tuple(tensor.shape),
                )
            )
        patch_tokens = tensor[:, 1:, :]
        patch_tokens = patch_tokens.reshape(
            tensor.size(0), grid_height, grid_width, tensor.size(2)
        )
        return patch_tokens.permute(0, 3, 1, 2)

    return reshape_transform


def get_target_layer(model):
    base_model = model.module if hasattr(model, "module") else model
    backbone = base_model.BACKBONE.base
    visual = backbone.visual if hasattr(backbone, "visual") else backbone
    if not hasattr(visual, "transformer"):
        raise ValueError("Grad-CAM currently supports CLIP/ViT transformer backbones")
    return visual.transformer.resblocks[-1].ln_1


def denormalize(image, mean, std):
    mean = image.new_tensor(mean).view(-1, 1, 1)
    std = image.new_tensor(std).view(-1, 1, 1)
    image = (image * std + mean).clamp(0, 1)
    return image.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)


def safe_stem(path):
    stem = Path(str(path)).stem
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in stem)


def generate_gradcam(model, val_loader, args, logger):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    target_layer = get_target_layer(model)
    reshape_transform = make_reshape_transform(
        cfg.INPUT.SIZE_TEST, cfg.MODEL.STRIDE_SIZE
    )
    modality_keys = [MODALITY_KEYS[name] for name in args.modalities]
    for modality in modality_keys:
        os.makedirs(os.path.join(args.output_dir, modality), exist_ok=True)

    sample_count = 0
    for batch in val_loader:
        images, _, _, camids, viewids, image_paths, text = batch
        images = {key: value.to(device) for key, value in images.items()}
        text = {key: value.to(device) for key, value in text.items()}
        camids = camids.to(device)
        viewids = viewids.to(device)
        batch_size = images["RGB"].size(0)
        save_count = min(batch_size, args.num_samples - sample_count)

        for modality in modality_keys:
            wrapper = LAMPBackboneWrapper(
                model=model,
                text=text,
                cam_label=camids,
                view_label=viewids,
                modality=modality,
            )
            input_tensor = images[modality]
            cam = BackboneGradCAM(
                model=wrapper,
                target_layer=target_layer,
                reshape_transform=reshape_transform,
            )
            try:
                grayscale_cams = cam(input_tensor)
            finally:
                cam.release()

            for index in range(save_count):
                source = denormalize(
                    input_tensor[index], cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD
                )
                visualization = overlay_cam(source, grayscale_cams[index])
                filename = "{:06d}_{}.jpg".format(
                    sample_count + index, safe_stem(image_paths[index])
                )
                output_path = os.path.join(args.output_dir, modality, filename)
                cv2.imwrite(output_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))

        sample_count += save_count
        logger.info("Generated Grad-CAM for %d/%d samples", sample_count, args.num_samples)
        if sample_count >= args.num_samples:
            break


def parse_args():
    parser = argparse.ArgumentParser(description="LAMP Grad-CAM visualization")
    parser.add_argument("--config_file", required=True, type=str)
    parser.add_argument(
        "--weight",
        default="",
        type=str,
        help="Checkpoint path. Falls back to TEST.WEIGHT from the config.",
    )
    parser.add_argument("--output_dir", default="./outputs/gradcam", type=str)
    parser.add_argument("--num_samples", default=16, type=int)
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=tuple(MODALITY_KEYS),
        default=list(MODALITY_KEYS),
    )
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    return parser.parse_args(), parser


def main():
    args, parser = parse_args()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    checkpoint = args.weight or cfg.TEST.WEIGHT
    if not checkpoint:
        parser.error("Provide --weight or set TEST.WEIGHT in the config")
    if args.num_samples < 1:
        parser.error("--num_samples must be positive")

    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.MODEL.DEVICE_ID
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger("LAMP.GradCAM", args.output_dir, if_train=False)
    logger.info("Loaded configuration: %s", args.config_file)

    _, _, val_loader, _, num_classes, camera_num, view_num = make_dataloader(cfg)
    model = make_model(
        cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num
    )
    model.load_param(checkpoint)
    logger.info("Loaded checkpoint: %s", checkpoint)
    generate_gradcam(model, val_loader, args, logger)


if __name__ == "__main__":
    main()
