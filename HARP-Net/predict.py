"""Predict segmentation masks from a saved HARP-Net checkpoint."""

import argparse
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
import yaml

from dataset import build_transform, image_to_chw, read_image
from HARPNet import load_trained_model
from utils import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True, type=Path, help="Directory containing config.yml and model.pth")
    parser.add_argument("--image", required=True, type=Path, help="Path to the input image")
    parser.add_argument("--output", required=True, type=Path, help="Path for the PNG mask")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--legacy_input_scaling", action="store_true",
                        help="Divide the normalized input by 255 for checkpoints trained with this extra scaling")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must be a PNG path")
    return args


def main():
    args = parse_args()
    config = yaml.safe_load((args.run_dir / "config.yml").read_text(encoding="utf-8"))
    device = resolve_device(args.device)
    image = read_image(args.image, config["input_channels"])
    original_size = image.shape[:2]
    processed = build_transform(config)(image=image)["image"]
    sample = torch.from_numpy(image_to_chw(processed)).unsqueeze(0).to(device)
    if args.legacy_input_scaling:
        sample = sample / 255
    model = load_trained_model(config, args.run_dir / "model.pth", device)
    with torch.inference_mode():
        logits = model(sample)
        logits = F.interpolate(logits, size=original_size, mode="bilinear", align_corners=False)
        masks = (logits[0].sigmoid() >= 0.5).to(torch.uint8).mul_(255).cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, mask in enumerate(masks):
        path = args.output
        if len(masks) > 1:
            path = path.with_name(f"{path.stem}_class{index}{path.suffix}")
        encoded, buffer = cv2.imencode(".png", mask)
        if not encoded:
            raise OSError(f"Unable to encode prediction: {path}")
        path.write_bytes(buffer.tobytes())
        print(f"Saved mask: {path}")


if __name__ == "__main__":
    main()
