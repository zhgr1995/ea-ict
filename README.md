# EA-ICT (CIFAR-LT)

Official PyTorch implementation for CIFAR-100-LT and CIFAR-10-LT main experiments of **Entropy-Adaptive Implicit Covariance Transfer (EA-ICT)**.

## Files

```text
.
├── ea_ict.py                     # Core EA-ICT statistics, reference retrieval, covariance transfer, and logit loss
├── models.py                     # Option-A ResNet-32 backbone and single-branch linear heads
├── train_cifar.py                # CIFAR-100-LT / CIFAR-10-LT Stage-1 & Stage-2 training and evaluation
├── configs/
│   └── main_hyperparams.json     # Unified hyperparameters used across all six CIFAR-LT settings
├── results/
│   └── cifar_main_results.csv    # Verified test accuracy, Macro-F1, and checkpoint SHA-256 hashes
├── requirements.txt
└── LICENSE
```

## Setup

```bash
pip install -r requirements.txt
```

## Hyperparameters

All six CIFAR-LT settings use standard Option-A ResNet-32 (single-branch inference $W \cdot \mathrm{normalize}(z) + b$), 200 Stage-1 epochs + 30 Stage-2 epochs, batch size 64, seed 42, unified reference threshold rule $n_{\min} = 0.4 N_{\max}$, covariance rank $r = 64$, $\lambda_{\mathrm{tr}} = 1.0$, $\beta = 0.5$, $\gamma = 0.5$, and frozen Stage-2 backbone (`lr_head = 0.05`, `weight_decay = 1e-4`).

| Setting | $n_{\min}$ | $k$ | $\alpha$ | $\beta$ | $\gamma$ | $\tau$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-100-LT (IF100) | 200 | 5 | 0.2 | 0.5 | 0.5 | 1.1 |
| CIFAR-100-LT (IF50) | 200 | 5 | 0.2 | 0.5 | 0.5 | 1.1 |
| CIFAR-100-LT (IF10) | 200 | 5 | 0.2 | 0.5 | 0.5 | 1.1 |
| CIFAR-10-LT (IF100) | 2000 | 2 | 0.1 | 0.5 | 0.5 | 1.4 |
| CIFAR-10-LT (IF50) | 2000 | 3 | 0.1 | 0.5 | 0.5 | 1.4 |
| CIFAR-10-LT (IF10) | 2000 | 4 | 0.1 | 0.5 | 0.5 | 1.4 |

## Results

Top-1 accuracy (%) on the balanced CIFAR-10 and CIFAR-100 test sets (10,000 images each):

| Setting | Stage 1 | EA-ICT (Ours) | Macro-F1 |
| :--- | :---: | :---: | :---: |
| CIFAR-100-LT (IF100) | 52.48 | **53.35** | 52.69 |
| CIFAR-100-LT (IF50) | 56.41 | **57.21** | 56.83 |
| CIFAR-100-LT (IF10) | 65.01 | **65.26** | 65.09 |
| CIFAR-10-LT (IF100) | 83.13 | **85.83** | 85.82 |
| CIFAR-10-LT (IF50) | 87.82 | **88.86** | 88.84 |
| CIFAR-10-LT (IF10) | 91.93 | **91.95** | 91.94 |

## Usage

Run end-to-end Stage-1 + Stage-2 training and evaluation on any of the six settings (`c100_if100`, `c100_if50`, `c100_if10`, `c10_if100`, `c10_if50`, `c10_if10`):

```bash
python train_cifar.py c100_if100 \
  --data-root /path/to/cifar-100-LT-100 \
  --output runs/c100_if100
```

To reuse an existing Stage-1 checkpoint and run only Stage-2 EA-ICT:

```bash
python train_cifar.py c100_if100 \
  --data-root /path/to/cifar-100-LT-100 \
  --stage1-ckpt runs/c100_if100/stage1.pth \
  --output runs/c100_if100_s2
```
