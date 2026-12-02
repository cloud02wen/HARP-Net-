import argparse
from pathlib import Path
from threading import Lock

import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from dataset import segmentation_split
from HARPNet import load_trained_model
from metrics import overlap_metrics
from utils import AverageMeter, count_params, resolve_device


METRICS = {
    "iou": "IoU", "dice": "Dice", "recall": "Recall/SE",
    "precision": "Precision", "specificity": "Specificity",
}


class CUDAGraphInference:
    @torch.inference_mode()
    def __init__(self, model, example):
        if not example.is_cuda or model.training:
            raise ValueError("CUDA Graph inference requires CUDA inputs and an evaluation model")

        self.model = model
        self._lock = Lock()
        self._input = example.clone(memory_format=torch.preserve_format)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(example.device):
            self._stream = torch.cuda.current_stream()
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(self._stream)
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    model(self._input)
            self._stream.wait_stream(capture_stream)
            with torch.cuda.graph(self._graph, stream=capture_stream):
                self._output = model(self._input)

    @torch.inference_mode()
    def __call__(self, images):
        if (
            images.device != self._input.device
            or images.shape != self._input.shape
            or images.dtype != self._input.dtype
            or images.stride() != self._input.stride()
            or torch.cuda.current_stream(images.device) != self._stream
        ):
            return self.model(images)

        with self._lock, torch.cuda.device(images.device):
            self._input.copy_(images)
            self._graph.replay()
            return self._output.clone(memory_format=torch.preserve_format)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a saved HARP-Net run and export its predicted masks.")
    parser.add_argument("--name", required=True, help="Name of the saved run directory")
    parser.add_argument("--output_dir", default="outputs", help="Parent directory of the saved run")
    parser.add_argument("--pred_dir", type=Path, help="Override the prediction folder (default: <run>/out_val)")
    parser.add_argument("--data_dir", help="Override the data path in the saved config")
    parser.add_argument("--num_workers", type=int, help="Override the saved worker count")
    parser.add_argument("--batch_size", type=int, help="Override the saved batch size")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--cuda_graph", action="store_true", help="Replay a CUDA graph for repeated input shapes")
    parser.add_argument("--profile", action="store_true", help="Report THOP MACs at the saved input size")
    parser.add_argument("--legacy_input_scaling", action="store_true",
                        help="Apply the extra post-normalization division by 255 used by older runs")
    return parser.parse_args()


def save_masks(prediction, image_ids, output_dir):
    masks = prediction.to(dtype=torch.uint8, device="cpu").mul_(255).numpy()
    channels = masks.shape[1]
    destinations = [output_dir] if channels == 1 else [output_dir / str(i) for i in range(channels)]
    suffix = ".jpg" if channels == 1 else ".png"
    encoder_options = [cv2.IMWRITE_JPEG_QUALITY, 75] if suffix == ".jpg" else []
    for folder in destinations:
        folder.mkdir(parents=True, exist_ok=True)
    for image_id, image_masks in zip(image_ids, masks):
        for folder, mask in zip(destinations, image_masks):
            path = folder / f"{image_id}{suffix}"
            encoded, buffer = cv2.imencode(suffix, mask, encoder_options)
            if not encoded:
                raise OSError(f"Unable to encode prediction: {path}")
            path.write_bytes(buffer.tobytes())


def main():
    args = parse_args()
    run_dir = Path(args.output_dir) / args.name
    prediction_dir = args.pred_dir or run_dir / "out_val"
    config = yaml.safe_load((run_dir / "config.yml").read_text(encoding="utf-8"))
    for key in ("data_dir", "batch_size", "num_workers"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    device = resolve_device(args.device)
    if args.cuda_graph and device.type != "cuda":
        raise SystemExit("--cuda_graph requires a CUDA device")
    _, validation_data = segmentation_split(config)
    loader = DataLoader(
        validation_data, batch_size=config["batch_size"], num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )
    model = load_trained_model(config, run_dir / "model.pth", device)

    print(f"HARP-Net | {args.name} | {device}")
    print(f"Parameters: {count_params(model) / 1e6:.4f} M")
    meters = {name: AverageMeter() for name in METRICS}
    with torch.inference_mode():
        if args.profile:
            from thop import profile

            example = torch.zeros(
                1, config["input_channels"], config["input_h"], config["input_w"], device=device
            )
            macs, _ = profile(model, inputs=(example,), verbose=False)
            print(f"THOP MACs: {macs / 1e9:.4f} G")

        predictor = model
        for images, target, meta in tqdm(loader, desc="Validation"):
            images = images.to(device, non_blocking=True)
            if args.legacy_input_scaling:
                images = images / 255
            if args.cuda_graph and predictor is model:
                predictor = CUDAGraphInference(model, images)
            logits = predictor(images)
            prediction = logits.sigmoid() >= 0.5
            scores = overlap_metrics(prediction, target.to(device, non_blocking=True))
            for name, score in scores.items():
                meters[name].update(score, len(images))
            save_masks(prediction, meta["img_id"], prediction_dir)

    for name, label in METRICS.items():
        print(f"{label:>11} {meters[name].avg:.4f}")
    print(f"Predictions saved to {prediction_dir}")


if __name__ == "__main__":
    main()
