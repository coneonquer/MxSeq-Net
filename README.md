# MxSeqNet

Medical Image Segmentation with Hybrid Architectures - A PyTorch library for 3D medical image segmentation combining CNNs, Transformers, Mamba, and xLSTM models.

## Features

- **Hybrid Architectures**: Combines CNNs, Vision Transformers, Mamba SSM, and xLSTM for robust 3D medical image segmentation
- **Multiple Model Variants**: 
  - `DEWTformerWave` : Dual-encoder with wavelet transforms and ResBlock branches
  - `DEWT` : Vision LSTM-based encoder
- **Advanced Fusion Modules**: Adaptive multi-frequency fusion with shared and local experts
- **3D Medical Imaging**: Optimized for volumetric medical data with sliding window inference
- **Deep Supervision**: Optional deep supervision for improved training

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

### Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- MONAI >= 1.3.0
- Mamba SSM >= 1.2.0
- Other dependencies listed in `requirements.txt`

## Quick Start

```python
from mxseqnet import DEWTformerWave

# Initialize model
model = DEWTformerWave(
    in_chans=1,
    out_chans=4,
    depths=[2, 2, 2, 2],
    feat_size=[48, 96, 192, 384],
    spatial_dims=3,
    do_ds=True
)

# Forward pass
import torch
x = torch.randn(1, 1, 96, 96, 96)  # [B, C, D, H, W]
output = model(x)
```

## Model Architecture

### DEWTformerWave (V19)

Dual-encoder architecture with:
- Left branch: Hybrid Mamba + Transformer encoder
- Right branch: ResBlock-based encoder
- Wavelet-based decoder with residual fusion
- Adaptive multi-frequency fusion (AMFE) modules

### Key Components

- **Vision LSTM**: Custom xLSTM implementation with windowed attention for long sequences
- **Hybrid State Models**: Combines Mamba SSM with Transformer/xLSTM blocks
- **Fusion Modules**: 
  - HMFF3D: Hybrid Multi-Frequency Fusion using DCT transforms
  - AdaptiveMixFusionExperts: Shared and local expert fusion
- **Wavelet Decoder**: Multi-scale wavelet reconstruction with residual connections

## Architecture Details

All models inherit from `SegmentationNetwork` base class which provides:
- Sliding window inference for large volumes
- Test-time augmentation (mirroring)
- Gaussian importance weighting
- Mixed precision inference support

## Citation

If you use this code in your research, please cite:

```bibtex
@software{mxseqnet2024,
  title=MxSeq-Net: Self-Supervised Pre-training and Mamba-xLSTM Sequence Networks for 3D Whole-Heart MRI Segmentation},
  author={cys},
  year={2026},
  url={https://github.com/coneonquer/mxseqnet}
}
```

## License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

Parts of this code are derived from:
- [DKFZ Medical Image Computing](https://github.com/MIC-DKFZ) - Apache 2.0 License
- [MONAI](https://github.com/Project-MONAI/MONAI) - Apache 2.0 License

## Acknowledgments

- Based on research in hybrid architectures for medical image segmentation
- Built on top of PyTorch, MONAI, and Mamba SSM frameworks
- Inspired by nnUNet, nnFormer, UNETR, Swin-UNETR, and SegMamba architectures
