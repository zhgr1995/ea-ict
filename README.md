# EA-ICT (CIFAR-LT)

Official PyTorch implementation for CIFAR-100-LT and CIFAR-10-LT main experiments of **Entropy-Adaptive Implicit Covariance Transfer (EA-ICT)** (strictly following Algorithm 1 and Eqs. 2–16).

## Files

```text
.
├── ea_ict.py                     # Core EA-ICT statistics, hard-threshold reference retrieval, covariance transfer, and logit loss
├── models.py                     # Option-A ResNet-32 backbone
├── train_cifar.py                # CIFAR-100-LT / CIFAR-10-LT Stage-1 & Stage-2 training and evaluation
├── configs/
│   └── main_hyperparams.json     # Hyperparameters used across all six CIFAR-LT settings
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

All six CIFAR-LT settings use standard Option-A ResNet-32 + linear classifier (`Wz + b`), single-view instance-balanced cross-entropy in Stage 1 (200 epochs, batch size 64, lr 0.1 with 5-epoch warmup and cosine annealing, weight decay 5e-4, seed 42), and joint encoder/classifier refinement in Stage 2 (30 epochs, batch size 128, encoder lr 1e-4, weight decay 5e-4) under the unified reference threshold rule $n_{\min} = 0.4 N_{\max}$, covariance rank $r = 64$, $\lambda_{\mathrm{tr}} = 1.0$, $\alpha = 0.1$, and $\gamma = 0.5$.

| Setting | $n_{\min}$ | $k$ | $\alpha$ | $\beta$ | $\gamma$ | $\eta$ | S2 Head LR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-100-LT (IF100) | 200 | 5 | 0.1 | 0.2 | 0.5 | 0.9999 | 0.10 |
| CIFAR-100-LT (IF50) | 200 | 5 | 0.1 | 0.2 | 0.5 | 0.9999 | 0.10 |
| CIFAR-100-LT (IF10) | 200 | 5 | 0.1 | 0.2 | 0.5 | 0.9999 | 0.10 |
| CIFAR-10-LT (IF100) | 2000 | 2 | 0.1 | 0.5 | 0.5 | 0.99999 | 0.05 |
| CIFAR-10-LT (IF50) | 2000 | 3 | 0.1 | 0.5 | 0.5 | 0.99999 | 0.05 |
| CIFAR-10-LT (IF10) | 2000 | 4 | 0.1 | 0.5 | 0.5 | 0.99999 | 0.05 |

## Results

Top-1 accuracy (%) on the balanced CIFAR-10 and CIFAR-100 test sets (10,000 images each):

| Setting | Stage 1 (CE) | EA-ICT (Ours) | Macro-F1 |
| :--- | :---: | :---: | :---: |
| CIFAR-100-LT (IF100) | 43.20 | **51.40** | 49.75 |
| CIFAR-100-LT (IF50) | 46.99 | **54.90** | 53.87 |
| CIFAR-100-LT (IF10) | 59.98 | **62.92** | 62.45 |
| CIFAR-10-LT (IF100) | 77.30 | **83.53** | 83.50 |
| CIFAR-10-LT (IF50) | 82.74 | **86.57** | 86.61 |
| CIFAR-10-LT (IF10) | 89.22 | **90.63** | 90.61 |

## Usage

```bash
python train_cifar.py c100_if100 \
  --data-root /path/to/cifar-100-LT-100 \
  --output runs/c100_if100
```

To reuse a saved Stage-1 checkpoint and run only Stage-2 EA-ICT:

```bash
python train_cifar.py c100_if100 \
  --data-root /path/to/cifar-100-LT-100 \
  --stage1-ckpt runs/c100_if100/stage1.pth \
  --output runs/c100_if100_s2
```
