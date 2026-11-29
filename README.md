# HARP-Net

This repository contains the official implementation of **HARP-Net: Hierarchical Adaptive Refinement with Structural Priors for Medical Image Segmentation**, which has been accepted for publication in *The Journal of Supercomputing*.

## Datasets

Follow the U-KAN instructions to prepare BUSI, GLAS, and CVC-ClinicDB. [U-KAN data preparation](https://github.com/CUHK-AIM-Group/U-KAN)

Place the prepared datasets under `inputs/` using the following directory structure.

```text
inputs/
├── busi/
│   ├── images/case.png
│   └── masks/0/case_mask.png
├── glas/
│   ├── images/case.png
│   └── masks/0/case.png
└── cvc/
    ├── images/case.png
    └── masks/0/case.png
```

## Installation

Use Python 3.10 and install PyTorch 2.4 or later for your hardware. Then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

## Evaluating HARP-Net

Place `config.yml` and `model.pth` in the corresponding run directory. For BUSI, place both files in `outputs/busi_HARPNet/` and run the following command.

```bash
python val.py --name busi_HARPNet --output_dir ./outputs
```

The evaluation script reports segmentation metrics and saves the predicted masks in the run directory's `out_val/` subdirectory.

## Training HARP-Net

To train on BUSI with 256 × 256 inputs, run the following command.

```bash
python train.py --dataset busi --input_w 256 --input_h 256 --name busi_HARPNet --data_dir ./inputs
```

The default input size is 512 × 512 for GLAS and 256 × 256 for BUSI and CVC-ClinicDB.

## References

- [U-KAN](https://github.com/CUHK-AIM-Group/U-KAN)
- [UWT-Net](https://github.com/zpc2002zpc/UWT-Net)
