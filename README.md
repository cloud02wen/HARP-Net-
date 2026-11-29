# HARP-Net

This repository is the official implementation of “HARP-Net: Hierarchical Adaptive Refinement with Structural Priors for Medical Image Segmentation” which is currently under review for publication in the The Journal of Supercomputing. 

## 数据集

BUSI、GLAS 和 CVC-ClinicDB 的数据准备参照 U-KAN。 [U-KAN 数据准备](https://github.com/CUHK-AIM-Group/U-KAN)

将准备好的数据按以下结构放在 `inputs/` 下。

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

## 环境安装

使用 Python 3.10，并根据设备安装 PyTorch 2.4 或更新版本。 
```bash
python -m pip install -r requirements.txt
```

## 评估 HARP-Net

将已训练的 `config.yml` 和 `model.pth` 放在对应的实验目录下。例如，将 BUSI 权重放在 `outputs/busi_HARPNet/`，运行以下命令。

```bash
python val.py --name busi_HARPNet --output_dir ./outputs
```

评估脚本报告分割指标，并将预测掩膜保存到实验目录中的 `out_val/`。

## 训练 HARP-Net

以 BUSI 为例，使用 256×256 的输入尺寸训练。

```bash
python train.py --dataset busi --input_w 256 --input_h 256 --name busi_HARPNet --data_dir ./inputs
```

GLAS 的默认输入尺寸为 512×512。BUSI 和 CVC-ClinicDB 默认使用 256×256。

## 参考

- [U-KAN](https://github.com/CUHK-AIM-Group/U-KAN)
- [UWT-Net](https://github.com/zpc2002zpc/UWT-Net)
