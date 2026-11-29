"""Train HARP-Net and save the checkpoint with the best validation IoU."""

import argparse
import csv
from pathlib import Path
import shutil

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

import losses
from dataset import DATASETS, segmentation_split
from HARPNet import build_model
from kan import KANLinear
from utils import AverageMeter, resolve_device, seed_torch, str2bool


LOSS_FUNCTIONS = {
    "BCEDiceLoss": losses.BCEDiceLoss,
    "LovaszHingeLoss": losses.LovaszHingeLoss,
    "BCEWithLogitsLoss": nn.BCEWithLogitsLoss,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", help="Run directory name (default: <dataset>_HARPNet)")
    parser.add_argument("--epochs", default=400, type=int)
    parser.add_argument("-b", "--batch_size", default=8, type=int)
    parser.add_argument("--dataseed", default=2981, type=int, help="Train/validation split seed")
    parser.add_argument("--seed", default=1029, type=int, help="Training seed")
    parser.add_argument("-a", "--arch", choices=("HARPNet", "HARP-Net", "UKAN"), default="HARPNet")
    parser.add_argument("--deep_supervision", default=False, type=str2bool,
                        help="Weight all five supervised predictions equally")
    parser.add_argument("--input_channels", default=3, type=int, choices=(1, 3))
    parser.add_argument("--num_classes", default=1, type=int)
    parser.add_argument("--input_w", type=int)
    parser.add_argument("--input_h", type=int)
    parser.add_argument("--input_list", type=lambda value: [int(part) for part in value.split(",")],
                        default=[128, 160, 256], help="Three comma-separated stage widths")
    parser.add_argument("--no_kan", action="store_true", help="Use linear token projections")
    parser.add_argument("--loss", default="BCEDiceLoss", choices=LOSS_FUNCTIONS)
    parser.add_argument("--dataset", default="cvc", type=str.lower, choices=DATASETS)
    parser.add_argument("--data_dir", default="inputs")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--num_workers", default=8, type=int)

    parser.add_argument("--optimizer", default="Adam", choices=("Adam", "SGD"))
    parser.add_argument("--lr", "--learning_rate", default=1e-4, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--nesterov", default=False, type=str2bool)
    parser.add_argument("--kan_lr", default=1e-2, type=float)
    parser.add_argument("--kan_weight_decay", default=1e-4, type=float)

    parser.add_argument("--scheduler", default="CosineAnnealingLR",
                        choices=("CosineAnnealingLR", "ReduceLROnPlateau", "MultiStepLR", "ConstantLR"))
    parser.add_argument("--min_lr", default=1e-5, type=float)
    parser.add_argument("--factor", default=0.1, type=float)
    parser.add_argument("--patience", default=2, type=int)
    parser.add_argument("--milestones", default="1,2")
    parser.add_argument("--gamma", default=2 / 3, type=float)
    parser.add_argument("--early_stopping", default=-1, type=int)

    config = vars(parser.parse_args())
    family, _, size = DATASETS[config["dataset"]]
    config["arch"] = "HARPNet"
    config["name"] = config["name"] or f"{family}_HARPNet"
    for axis in ("input_h", "input_w"):
        if config[axis] is None:
            config[axis] = size
        if config[axis] < 8:
            parser.error(f"--{axis} must be at least 8")
    if min(config["epochs"], config["batch_size"], config["num_classes"]) < 1:
        parser.error("--epochs, --batch_size and --num_classes must be positive")
    return config


def make_optimizer(model, config):
    kan_parameters = [
        parameter for module in model.modules() if isinstance(module, KANLinear)
        for parameter in module.parameters(recurse=False)
    ]
    kan_ids = {id(parameter) for parameter in kan_parameters}
    groups = [{
        "params": [parameter for parameter in model.parameters() if id(parameter) not in kan_ids],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
    }]
    if kan_parameters:
        groups.append({
            "params": kan_parameters,
            "lr": config["kan_lr"],
            "weight_decay": config["kan_weight_decay"],
        })
    if config["optimizer"] == "SGD":
        return torch.optim.SGD(groups, momentum=config["momentum"], nesterov=config["nesterov"])
    return torch.optim.Adam(groups)


def make_scheduler(optimizer, config):
    name = config["scheduler"]
    if name == "CosineAnnealingLR":
        return lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=config["min_lr"])
    if name == "ReduceLROnPlateau":
        return lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=config["factor"], patience=config["patience"], min_lr=config["min_lr"]
        )
    if name == "MultiStepLR":
        milestones = [int(epoch) for epoch in config["milestones"].split(",")]
        return lr_scheduler.MultiStepLR(optimizer, milestones, gamma=config["gamma"])
    return None


def supervised_loss(outputs, target, criterion, equal_weights):
    final, *auxiliary = outputs
    final_loss = criterion(final, target)
    # Supervise each prediction at its native scale with a discrete target mask.
    aux_losses = [
        criterion(logits, F.interpolate(target, size=logits.shape[-2:], mode="nearest"))
        for logits in auxiliary
    ]
    if equal_weights:
        return (final_loss + sum(aux_losses)) / (len(aux_losses) + 1)
    return final_loss + 0.4 * sum(aux_losses) / len(aux_losses)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    meters = {name: AverageMeter() for name in ("loss", "iou", "dice")}
    with torch.set_grad_enabled(training), tqdm(loader, desc="Train" if training else "Validation") as progress:
        for images, target, _ in progress:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                logits = outputs[0]
                loss = supervised_loss(outputs, target, criterion, model.deep_supervision)
                loss.backward()
                optimizer.step()
            else:
                logits = model(images)
                loss = criterion(logits, target)

            with torch.no_grad():
                prediction = logits.sigmoid() > 0.5
                foreground = target > 0.5
                intersection = (prediction & foreground).sum()
                union = (prediction | foreground).sum()
                iou = ((intersection + 1e-5) / (union + 1e-5)).item()
            values = {"loss": loss.item(), "iou": iou, "dice": 2 * iou / (1 + iou)}
            for name, meter in meters.items():
                meter.update(values[name], images.shape[0])
            progress.set_postfix({name: f"{meter.avg:.4f}" for name, meter in meters.items()})
    return {name: meter.avg for name, meter in meters.items()}


def main():
    from tensorboardX import SummaryWriter

    config = parse_args()
    seed_torch(config["seed"])
    device = resolve_device(config["device"])
    train_data, val_data = segmentation_split(config, include_train=True)
    loader_options = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_data, shuffle=True, drop_last=True, **loader_options)
    val_loader = DataLoader(val_data, **loader_options)
    if not len(train_loader):
        raise ValueError("Training split is smaller than the batch size. Reduce --batch_size.")

    model = build_model(config).to(device)
    criterion = LOSS_FUNCTIONS[config["loss"]]().to(device)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config)

    run_dir = Path(config["output_dir"]) / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    for filename in ("train.py", "HARPNet.py"):
        source = Path(__file__).resolve().with_name(filename)
        if source != (run_dir / filename).resolve():
            shutil.copy2(source, run_dir / filename)
    print(f"HARP-Net | {config['dataset']} | {device} | {run_dir}")

    columns = ("epoch", "lr", "loss", "iou", "val_loss", "val_iou", "val_dice")
    best_iou, best_dice, stale_epochs = float("-inf"), 0.0, 0
    with (run_dir / "log.csv").open("w", encoding="utf-8", newline="") as logfile, SummaryWriter(str(run_dir)) as writer:
        log = csv.DictWriter(logfile, fieldnames=columns)
        log.writeheader()
        for epoch in range(config["epochs"]):
            print(f"Epoch {epoch + 1}/{config['epochs']}")
            learning_rate = optimizer.param_groups[0]["lr"]
            train_stats = run_epoch(model, train_loader, criterion, device, optimizer)
            val_stats = run_epoch(model, val_loader, criterion, device)
            if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_stats["loss"])
            elif scheduler is not None:
                scheduler.step()

            log.writerow({
                "epoch": epoch, "lr": learning_rate, "loss": train_stats["loss"],
                "iou": train_stats["iou"], **{f"val_{name}": score for name, score in val_stats.items()},
            })
            logfile.flush()
            if val_stats["iou"] > best_iou:
                torch.save(model.state_dict(), run_dir / "model.pth")
                best_iou, best_dice = val_stats["iou"], val_stats["dice"]
                stale_epochs = 0
                print(f"Saved best checkpoint (IoU {best_iou:.4f}, Dice {best_dice:.4f})")
            else:
                stale_epochs += 1

            for scope, stats in (("train", train_stats), ("val", val_stats)):
                for name, score in stats.items():
                    writer.add_scalar(f"{scope}/{name}", score, epoch)
            writer.add_scalar("val/best_iou_value", best_iou, epoch)
            writer.add_scalar("val/best_dice_value", best_dice, epoch)
            if stale_epochs and 0 <= config["early_stopping"] <= stale_epochs:
                print("Early stopping")
                break


if __name__ == "__main__":
    main()
