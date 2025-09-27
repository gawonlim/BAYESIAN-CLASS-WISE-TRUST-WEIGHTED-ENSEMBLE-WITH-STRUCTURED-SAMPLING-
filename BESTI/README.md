# BESTI: Balanced Ensemble for Long-Tailed Image Classification

A PyTorch implementation for training and evaluating ensemble models on long-tailed datasets, designed for ICLR 2026 submission.

## Overview

This project implements a novel ensemble learning approach for handling class imbalance in long-tailed image classification datasets. The method trains multiple models on progressively imbalanced subsets and combines their predictions using various precision-based weighting strategies.

## Features

- **Progressive Training**: Train models on datasets with increasing class imbalance
- **Multiple Ensemble Strategies**: 
  - Naive averaging
  - Model-level precision weighting
  - Class-level precision weighting
  - Classwise precision weighting
- **Support for Multiple Architectures**: ResNet, Wide ResNet, Vision Transformer, ResNeXt
- **Comprehensive Evaluation**: Micro/macro accuracy, many/medium/few-shot performance
- **Flexible Loss Functions**: Cross-entropy and Balanced Softmax Loss

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.12+
- CUDA (recommended for GPU acceleration)

### Dependencies

```bash
pip install torch torchvision
pip install numpy pandas scikit-learn
pip install timm
```

## Usage

### Basic Training and Evaluation

```bash
python besti_icrl2026.py --dataset cifar100lt --model resnet32 --epochs 180
```

### Using Pre-trained Models

```bash
python besti_icrl2026.py --dataset cifar100lt --model resnet32 --models_in saved_models
```

### Available Arguments

- `--dataset`: Dataset name (default: "cifar100lt")
- `--subset`: CSV column name for thresholds (default: "decay_0.9")
- `--model`: Backbone architecture (resnet32, wrn28, vit, resnext50, resnet152)
- `--epochs`: Training epochs (default: 180)
- `--batch_size`: Batch size (default: 64)
- `--loss`: Loss function identifier (default: "bsm")
- `--ensemble`: Ensemble strategy (naive, model_prec, class_prec, classwise)
- `--seed`: Random seed (default: 40)

## Dataset Structure

The code expects datasets to be organized with:
- Training and test data loaders
- Class count information
- Support for long-tailed distribution

## Model Architectures

- **ResNet32**: Custom ResNet implementation
- **WRN28**: Wide ResNet-28
- **ViT**: Vision Transformer (vit_base_patch16_224)
- **ResNeXt50**: ResNeXt-50-32x4d
- **ResNet152**: ResNet-152 with ImageNet pretraining

## Ensemble Strategies

1. **Naive**: Simple averaging of softmax probabilities
2. **Model Precision**: Weight by average model precision
3. **Class Precision**: Weight by per-class precision
4. **Classwise**: Dynamic weighting based on class-specific model performance

## Output

The script generates:
- Model checkpoints in `{dataset}_saved_models/`
- Evaluation results in `{dataset}_results/`
- Detailed classification reports with per-class metrics

## File Structure

```
BESTI/
├── besti_icrl2026.py          # Main training and evaluation script
├── datasets_lt.py             # Dataset loading utilities
├── backbones.py               # Model architecture definitions
├── loss_functions.py          # Loss function implementations
├── utils.py                   # Utility functions
├── subsets/                   # Threshold configuration files
└── README.md                  # This file
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{besti2026,
  title={BESTI: Balanced Ensemble for Long-Tailed Image Classification},
  author={[Authors]},
  journal={ICLR},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- PyTorch team for the deep learning framework
- TIMM library for vision transformer implementations
- The long-tailed learning community for datasets and baselines
