#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CIFAR-100-LT and CIFAR-10-LT training and evaluation entry point for EA-ICT
(strictly following Algorithm 1 and Eqs. 2-16 of the paper)."""

import argparse
import json
import math
import os
import pickle
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ea_ict import (
    build_covariance_transfer,
    ea_ict_logit_loss,
    effective_number_weights,
    extract_class_statistics,
)
from models import ResNet32

CIFAR_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Cutout:
    def __init__(self, length: int = 16):
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.length <= 0:
            return img
        _, h, w = img.shape
        y = int(torch.randint(h, (1,)).item())
        x = int(torch.randint(w, (1,)).item())
        y1, y2 = max(0, y - self.length // 2), min(h, y + self.length // 2)
        x1, x2 = max(0, x - self.length // 2), min(w, x + self.length // 2)
        out = img.clone()
        out[:, y1:y2, x1:x2] = 0.0
        return out


def build_transforms(cifar_version: str):
    mean, std = CIFAR_STATS[cifar_version]
    norm = T.Normalize(mean, std)
    t_eval = T.Compose([T.ToTensor(), norm])
    t_train = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.AutoAugment(T.AutoAugmentPolicy.CIFAR10),
        T.ToTensor(),
        norm,
        Cutout(16),
    ])
    return t_train, t_eval


def unpickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def load_local_cifar_lt(data_root: str, cifar_version: str):
    num_classes = 100 if cifar_version == "cifar100" else 10
    tr_entry = unpickle(os.path.join(data_root, "train_lt"))
    parent = os.path.dirname(os.path.abspath(data_root))
    test_candidates = [
        os.path.join(data_root, "test_batch"),
        os.path.join(data_root, "test"),
        os.path.join(parent, "cifar-100-python", "test"),
        os.path.join(parent, "cifar-10-batches-py", "test_batch"),
    ]
    te_entry = None
    for cand in test_candidates:
        if os.path.isfile(cand):
            te_entry = unpickle(cand)
            break
    if te_entry is None:
        raise FileNotFoundError(f"Cannot locate CIFAR test file under {data_root} or {parent}")

    def _parse(entry):
        imgs = entry.get("data", entry.get(b"data"))
        if imgs.ndim == 2:
            imgs = imgs.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        keys = ("fine_labels", b"fine_labels", "labels", b"labels") if cifar_version == "cifar100" else ("labels", b"labels", "fine_labels", b"fine_labels")
        lbls = next(entry[k] for k in keys if k in entry)
        return np.ascontiguousarray(imgs), [int(y) for y in lbls]

    tr_imgs, tr_lbls = _parse(tr_entry)
    te_imgs, te_lbls = _parse(te_entry)
    counts = np.bincount(tr_lbls, minlength=num_classes).tolist()
    return (tr_imgs, tr_lbls, counts), (te_imgs, te_lbls)


class MemoryCIFARSubset(Dataset):
    def __init__(self, images: np.ndarray, labels: list[int], transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.transform(Image.fromarray(self.images[idx])), self.labels[idx]


def mixup_batch(images, labels, alpha: float):
    if alpha <= 0.0:
        return images, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    order = torch.randperm(len(images), device=images.device)
    return lam * images + (1.0 - lam) * images[order], labels, labels[order], lam


@torch.no_grad()
def evaluate(encoder, head, loader, num_classes: int, device):
    encoder.eval()
    head.eval()
    support = torch.zeros(num_classes, dtype=torch.long)
    pred_cnt = torch.zeros(num_classes, dtype=torch.long)
    tp = torch.zeros(num_classes, dtype=torch.long)
    correct, total = 0, 0
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        lbls = torch.as_tensor(lbls, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            preds = head(encoder(imgs)).argmax(1)
        correct += int((preds == lbls).sum().item())
        total += len(lbls)
        yc, pc = lbls.cpu(), preds.cpu()
        support += torch.bincount(yc, minlength=num_classes)
        pred_cnt += torch.bincount(pc, minlength=num_classes)
        tp += torch.bincount(yc[yc == pc], minlength=num_classes)
    recall = tp.double() / support.clamp_min(1)
    f1 = 2.0 * tp.double() / (support + pred_cnt).clamp_min(1)
    return {
        "test_acc": round(100.0 * correct / total, 4),
        "test_bal_acc": round(100.0 * float(recall.mean().item()), 4),
        "test_macro_f1": round(100.0 * float(f1.mean().item()), 4),
    }


def load_setting_config(setting: str, config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    if setting not in cfg_all["cifar"]:
        raise ValueError(f"Unknown setting '{setting}'. Choose from: {list(cfg_all['cifar'].keys())}")
    merged = dict(cfg_all["shared"])
    merged.update(cfg_all["cifar"][setting])
    return merged


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate EA-ICT on CIFAR-100-LT / CIFAR-10-LT.")
    parser.add_argument("setting", choices=["c100_if100", "c100_if50", "c100_if10", "c10_if100", "c10_if50", "c10_if10"])
    parser.add_argument("--data-root", required=True, help="Directory containing train_lt (and CIFAR test batch)")
    parser.add_argument("--output", required=True, help="Output directory for checkpoints and metrics")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "main_hyperparams.json"))
    parser.add_argument("--stage1-ckpt", default=None, help="Optional pretrained Stage-1 checkpoint to skip Stage 1")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader worker processes (default: 4)")
    args = parser.parse_args()

    cfg = load_setting_config(args.setting, args.config)
    workers = int(args.workers if args.workers is not None else cfg.get("workers", 4))
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cifar_ver = cfg["cifar_version"]
    num_classes = int(cfg["classes"])
    (tr_i, tr_l, counts), (te_i, te_l) = load_local_cifar_lt(args.data_root, cifar_ver)
    n_min = int(round(cfg["n_min_ratio"] * max(counts)))
    t_train, t_eval = build_transforms(cifar_ver)

    tr_ds = MemoryCIFARSubset(tr_i, tr_l, t_train)
    tr_eval_loader = DataLoader(MemoryCIFARSubset(tr_i, tr_l, t_eval), batch_size=256, shuffle=False, pin_memory=True)
    te_loader = DataLoader(MemoryCIFARSubset(te_i, te_l, t_eval), batch_size=256, shuffle=False, pin_memory=True)

    set_seed(int(cfg["seed"]))
    encoder = ResNet32().to(device)
    head = nn.Linear(encoder.feat_dim, num_classes).to(device)
    t0 = time.time()

    # --- Stage 1: Single-view instance-balanced Cross-Entropy (Algorithm 1, Step 2.1) ---
    s1_ckpt_path = args.stage1_ckpt or os.path.join(args.output, "stage1.pth")
    if args.stage1_ckpt is not None and os.path.isfile(args.stage1_ckpt):
        ck = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["encoder"])
        head.load_state_dict(ck["head"])
    else:
        opt1 = torch.optim.SGD(
            [{"params": encoder.parameters(), "lr": cfg["s1_lr"]}, {"params": head.parameters(), "lr": cfg["s1_lr"]}],
            momentum=cfg["s1_momentum"], weight_decay=cfg["s1_weight_decay"],
        )
        scaler1 = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        tr_loader1 = DataLoader(
            tr_ds, batch_size=int(cfg["s1_batch_size"]), shuffle=True, num_workers=workers,
            pin_memory=True, persistent_workers=(workers > 0),
            generator=torch.Generator().manual_seed(int(cfg["seed"])),
        )
        s1_epochs = int(cfg["s1_epochs"])
        warmup = int(cfg["s1_warmup_epochs"])
        for ep in range(1, s1_epochs + 1):
            lr_now = cfg["s1_lr"] * ep / warmup if ep <= warmup else cfg["s1_lr"] * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, s1_epochs - warmup)))
            for pg in opt1.param_groups:
                pg["lr"] = lr_now
            encoder.train()
            head.train()
            use_mix = float(cfg["s1_mixup_alpha"]) if ep <= s1_epochs - int(cfg["s1_mix_off_last"]) else 0.0
            for imgs, lbls in tr_loader1:
                imgs = imgs.to(device, non_blocking=True)
                lbls = torch.as_tensor(lbls, device=device, dtype=torch.long)
                imgs_m, ya, yb, lam_m = mixup_batch(imgs, lbls, use_mix)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = head(encoder(imgs_m))
                    loss = lam_m * F.cross_entropy(logits, ya) + (1.0 - lam_m) * F.cross_entropy(logits, yb)
                scaler1.scale(loss).backward()
                scaler1.step(opt1)
                scaler1.update()
        torch.save({"encoder": encoder.state_dict(), "head": head.state_dict(), "epoch": s1_epochs}, s1_ckpt_path)

    s1_metrics = evaluate(encoder, head, te_loader, num_classes, device)

    # --- Stage 2: Entropy-Adaptive Implicit Covariance Transfer (Algorithm 1, Steps 3-4) ---
    means, factors, u_vec = extract_class_statistics(encoder, head, tr_eval_loader, num_classes, int(cfg["cov_rank"]), device)
    mean_shift, factors_use, n_ref, eff_k = build_covariance_transfer(
        means, factors, counts, n_min=n_min, cov_k=int(cfg["k"]), lambda_tr=float(cfg["lambda_tr"]), rank=int(cfg["cov_rank"])
    )
    mean_shift = mean_shift.to(device)
    factors_use = factors_use.to(device)
    u_vec = u_vec.to(device)

    set_seed(int(cfg["seed"]))
    beta_by_class = float(cfg["beta"]) * (1.0 + float(cfg["gamma"]) * u_vec)
    cls_weights = effective_number_weights(counts, float(cfg["eta"]), device)
    opt2 = torch.optim.SGD(
        [{"params": encoder.parameters(), "lr": cfg["s2_lr_backbone"]}, {"params": head.parameters(), "lr": cfg["s2_lr_head"]}],
        momentum=cfg["s2_momentum"], weight_decay=cfg["s2_weight_decay"],
    )
    s2_epochs = int(cfg["s2_epochs"])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, s2_epochs)
    scaler2 = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    tr_loader2 = DataLoader(
        tr_ds, batch_size=int(cfg["s2_batch_size"]), shuffle=True, num_workers=workers,
        pin_memory=True, persistent_workers=(workers > 0),
        generator=torch.Generator().manual_seed(int(cfg["seed"]) + 100),
    )

    for ep in range(1, s2_epochs + 1):
        encoder.train()
        head.train()
        decay = 1.0 - ep / s2_epochs
        for imgs, lbls in tr_loader2:
            imgs = imgs.to(device, non_blocking=True)
            lbls = torch.as_tensor(lbls, device=device, dtype=torch.long)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                feats = encoder(imgs)
            with torch.amp.autocast("cuda", enabled=False):
                loss = ea_ict_logit_loss(
                    feats.float(), lbls, head, mean_shift, factors_use,
                    beta_by_class, cls_weights, alpha=float(cfg["alpha"]), decay=decay,
                )
            scaler2.scale(loss).backward()
            scaler2.step(opt2)
            scaler2.update()
        sched2.step()

    s2_metrics = evaluate(encoder, head, te_loader, num_classes, device)
    torch.save({"encoder": encoder.state_dict(), "head": head.state_dict(), "epoch": s2_epochs, "metrics": s2_metrics},
               os.path.join(args.output, "eaict_final.pth"))

    summary = {
        "setting": args.setting,
        "n_min": n_min,
        "n_ref": n_ref,
        "k": eff_k,
        "alpha": cfg["alpha"],
        "beta": cfg["beta"],
        "gamma": cfg["gamma"],
        "eta": cfg["eta"],
        "stage1": s1_metrics,
        "stage2": s2_metrics,
        "total_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.output, "result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
