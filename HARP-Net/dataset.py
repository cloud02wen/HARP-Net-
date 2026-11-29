"""Dataset layout and shared training/validation preprocessing."""

from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset as TorchDataset
import tifffile


_TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*")
DATASETS = {
    "busi": ("busi", "_mask.png", 256),
    "glas": ("glas", ".png", 512),
    "cvc": ("cvc", ".png", 256),
    "cvc-clinicdb": ("cvc", ".png", 256),
}


def _is_tiff(path):
    with open(path, "rb") as handle:
        return handle.read(4) in _TIFF_SIGNATURES


def read_image(path, channels=3):
    flag = cv2.IMREAD_GRAYSCALE if channels == 1 else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    # Keep OpenCV decoding for existing weights, including CVC's grayscale TIFF tags.
    if image is not None:
        return image
    if not _is_tiff(path):
        raise ValueError(f"Unable to decode image: {path}")
    image = tifffile.imread(path)
    if image.ndim == 2:
        return image if channels == 1 else np.repeat(image[..., None], 3, axis=2)
    image = image[..., :3]
    conversion = cv2.COLOR_RGB2GRAY if channels == 1 else cv2.COLOR_RGB2BGR
    return cv2.cvtColor(image, conversion)


def _read_mask(path):
    if _is_tiff(path):
        mask = tifffile.imread(path)
        return mask[..., 0] if mask.ndim == 3 else mask
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


class Dataset(TorchDataset):
    """Read matching images and binary masks from one subdirectory per class."""

    def __init__(
        self, img_ids, img_dir, mask_dir, img_ext, mask_ext, num_classes, transform=None,
        input_channels=3,
    ):
        self.img_ids = img_ids
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = num_classes
        self.transform = transform
        self.input_channels = input_channels

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, index):
        img_id = self.img_ids[index]
        image_path = self.img_dir / (img_id + self.img_ext)
        image = read_image(image_path, self.input_channels)

        masks = []
        for channel in range(self.num_classes):
            path = self.mask_dir / str(channel) / (img_id + self.mask_ext)
            mask = _read_mask(path)
            if mask is None:
                raise ValueError(f"Unable to decode mask: {path}")
            masks.append(mask)
        mask = np.stack(masks, axis=-1)

        if self.transform is not None:
            sample = self.transform(image=image, mask=mask)
            image, mask = sample["image"], sample["mask"]
        if mask.ndim == 2:
            mask = mask[..., None]
        mask = (mask > 0).astype(np.float32).transpose(2, 0, 1)
        return image_to_chw(image), mask, {"img_id": img_id}


def image_to_chw(image):
    if image.ndim == 2:
        image = image[..., None]
    return image.astype(np.float32).transpose(2, 0, 1)


def build_transform(config, *, augment=False):
    """Use the checkpoint's input size and channel normalization for inference."""
    import albumentations as A

    transforms = []
    if augment:
        transforms.extend([
            A.RandomRotate90(p=0.5),
            A.OneOf([
                A.HorizontalFlip(p=1),
                A.VerticalFlip(p=1),
                A.Compose([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)]),
            ], p=0.5),
        ])
    grayscale = config["input_channels"] == 1
    normalize = A.Normalize(mean=(0.5,), std=(0.5,)) if grayscale else A.Normalize()
    transforms.extend([A.Resize(config["input_h"], config["input_w"]), normalize])
    return A.Compose(transforms)


def segmentation_split(config, *, include_train=False):
    """Use the same sorted image IDs and split seed for both entry points."""
    from sklearn.model_selection import train_test_split

    requested = config["dataset"]
    family, mask_ext, _ = DATASETS[requested.casefold()]
    root = Path(config["data_dir"])
    folder = root / requested
    if not folder.is_dir() and root.is_dir():
        folders = {path.name.casefold(): path for path in sorted(root.iterdir()) if path.is_dir()}
        folder = folders.get(requested.casefold(), folders.get(family, folder))
        if not folder.is_dir() and family == "cvc":
            folder = folders.get("cvc-clinicdb", folder)

    image_dir = folder / "images"
    image_ids = sorted(path.stem for path in image_dir.glob("*.png"))
    if len(image_ids) < 2:
        raise ValueError(f"Expected at least two PNG images in {image_dir}")
    train_ids, val_ids = train_test_split(
        image_ids, test_size=0.2, random_state=config["dataseed"]
    )
    def make_dataset(ids, augment=False):
        return Dataset(
            ids, image_dir, folder / "masks", ".png", mask_ext, config["num_classes"],
            transform=build_transform(config, augment=augment),
            input_channels=config["input_channels"],
        )

    train = make_dataset(train_ids, augment=True) if include_train else None
    return train, make_dataset(val_ids)
