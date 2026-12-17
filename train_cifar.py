#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CIFAR-100-LT and CIFAR-10-LT training and evaluation entry point for EA-ICT."""

import argparse
import json
import math
import os
import pickle
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ea_ict import build_covariance_transfer, ea_ict_logit_loss, extract_class_statistics
from models import NormedLinear, NormFeatLinearHead, ResNet32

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
    t_ra = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ToTensor(),
        norm,
        Cutout(16),
    ])
    t_aa = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.AutoAugment(T.AutoAugmentPolicy.CIFAR10),
        T.ToTensor(),
        norm,
        Cutout(16),
    ])
    return t_ra, t_aa, t_eval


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


class SingleViewDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: list[int], transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.transform(Image.fromarray(self.images[idx])), self.labels[idx]


class TwoViewDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: list[int], t1, t2):
        self.images = images
        self.labels = labels
        self.t1 = t1
        self.t2 = t2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        return self.t1(img), self.t2(img), self.labels[idx]


def cutmix_or_mixup(images, labels, mixup_alpha: float = 0.5, cutmix_alpha: float = 1.0, prob: float = 0.5):
    if np.random.rand() < prob:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        order = torch.randperm(len(images), device=images.device)
        _, _, h, w = images.shape
        cut_rat = math.sqrt(1.0 - lam)
        cw, ch = int(w * cut_rat), int(h * cut_rat)
        cx, cy = int(np.random.randint(w)), int(np.random.randint(h))
        x1, y1 = max(0, cx - cw // 2), max(0, cy - ch // 2)
        x2, y2 = min(w, cx + cw // 2), min(h, cy + ch // 2)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[order, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
        return mixed, labels, labels[order], lam
    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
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
    args = parser.parse_args()

    cfg = load_setting_config(args.setting, args.config)
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cifar_ver = cfg["cifar_version"]
    num_classes = int(cfg["classes"])
    (tr_i, tr_l, counts), (te_i, te_l) = load_local_cifar_lt(args.data_root, cifar_ver)
    n_min = int(round(cfg["n_min_ratio"] * max(counts)))
    t_ra, t_aa, t_eval = build_transforms(cifar_ver)

    tr_2v_ds = TwoViewDataset(tr_i, tr_l, t_ra, t_aa)
    tr_s2_ds = SingleViewDataset(tr_i, tr_l, t_ra)
    tr_eval_loader = DataLoader(SingleViewDataset(tr_i, tr_l, t_eval), batch_size=256, shuffle=False, pin_memory=True)
    te_loader = DataLoader(SingleViewDataset(te_i, te_l, t_eval), batch_size=256, shuffle=False, pin_memory=True)

    prior = torch.tensor(counts, dtype=torch.float32, device=device)
    log_prior = (prior / prior.sum()).clamp_min(1e-12).log()
    scale = float(cfg["head_scale"])

    encoder = ResNet32().to(device)
    s1_head = NormedLinear(encoder.feat_dim, num_classes, scale=scale).to(device)
    t0 = time.time()

    # --- Stage 1 ---
    s1_ckpt_path = args.stage1_ckpt or os.path.join(args.output, "stage1.pth")
    if args.stage1_ckpt is not None and os.path.isfile(args.stage1_ckpt):
        ck = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["encoder"])
        s1_head.load_state_dict(ck["head"])
    else:
        set_seed(int(cfg["seed"]))
        opt1 = torch.optim.SGD(
            [{"params": encoder.parameters(), "lr": cfg["s1_lr"]}, {"params": s1_head.parameters(), "lr": cfg["s1_lr"]}],
            momentum=cfg["s1_momentum"], weight_decay=cfg["s1_weight_decay"],
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        tr_loader1 = DataLoader(
            tr_2v_ds, batch_size=cfg["batch_size"], shuffle=True, pin_memory=True,
            generator=torch.Generator().manual_seed(int(cfg["seed"])),
        )
        s1_epochs = int(cfg["s1_epochs"])
        warmup = int(cfg["s1_warmup_epochs"])
        for ep in range(1, s1_epochs + 1):
            lr_now = cfg["s1_lr"] * ep / warmup if ep <= warmup else cfg["s1_lr"] * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, s1_epochs - warmup)))
            for pg in opt1.param_groups:
                pg["lr"] = lr_now
            encoder.train()
            s1_head.train()
            use_mix = (ep <= s1_epochs - int(cfg["s1_mix_off_last"]))
            for v1, v2, lbls in tr_loader1:
                v1, v2 = v1.to(device, non_blocking=True), v2.to(device, non_blocking=True)
                lbls = torch.as_tensor(lbls, device=device, dtype=torch.long)
                v1_m, ya, yb, lam_m = (
                    cutmix_or_mixup(v1, lbls, cfg["s1_mixup_alpha"], cfg["s1_cutmix_alpha"]) if use_mix else (v1, lbls, lbls, 1.0)
                )
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    l1, l2 = s1_head(encoder(torch.cat([v1_m, v2], dim=0))).chunk(2, dim=0)
                    l1_adj = l1 + float(cfg["s1_tau_view1"]) * log_prior.unsqueeze(0)
                    l2_adj = l2 + float(cfg["s1_tau_view2"]) * log_prior.unsqueeze(0)
                    loss = 0.5 * (
                        lam_m * F.cross_entropy(l1_adj, ya)
                        + (1.0 - lam_m) * F.cross_entropy(l1_adj, yb)
                        + F.cross_entropy(l2_adj, lbls)
                    )
                scaler.scale(loss).backward()
                scaler.step(opt1)
                scaler.update()
        torch.save({"encoder": encoder.state_dict(), "head": s1_head.state_dict(), "epoch": s1_epochs}, s1_ckpt_path)

    s1_metrics = evaluate(encoder, s1_head, te_loader, num_classes, device)

    # --- Stage 2: Frozen-backbone EA-ICT ---
    means, factors, u_vec = extract_class_statistics(encoder, s1_head, tr_eval_loader, num_classes, int(cfg["cov_rank"]), device)
    mean_shift, factors_use, n_ref, eff_k = build_covariance_transfer(
        means, factors, counts, n_min=n_min, cov_k=int(cfg["k"]), lambda_tr=float(cfg["lambda_tr"]), rank=int(cfg["cov_rank"])
    )
    mean_shift = mean_shift.to(device)
    factors_use = factors_use.to(device)
    u_vec = u_vec.to(device)

    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    set_seed(int(cfg["seed"]))
    head = NormFeatLinearHead(encoder.feat_dim, num_classes).to(device)
    with torch.no_grad():
        head.weight.copy_(scale * F.normalize(s1_head.weight, dim=1))
        head.bias.zero_()

    beta_by_class = float(cfg["beta"]) * (1.0 + float(cfg["gamma"]) * u_vec)
    opt2 = torch.optim.SGD(head.parameters(), lr=cfg["s2_lr_head"], momentum=cfg["s2_momentum"], weight_decay=cfg["s2_weight_decay"])
    s2_epochs = int(cfg["s2_epochs"])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, s2_epochs)
    tr_loader2 = DataLoader(
        tr_s2_ds, batch_size=cfg["batch_size"], shuffle=True, pin_memory=True,
        generator=torch.Generator().manual_seed(int(cfg["seed"]) + 100),
    )

    for ep in range(1, s2_epochs + 1):
        head.train()
        decay = max(float(cfg["decay_floor"]), 1.0 - ep / s2_epochs)
        for imgs, lbls in tr_loader2:
            imgs = imgs.to(device, non_blocking=True)
            lbls = torch.as_tensor(lbls, device=device, dtype=torch.long)
            with torch.no_grad():
                feats_n = F.normalize(encoder(imgs).float(), dim=1)
            opt2.zero_grad(set_to_none=True)
            loss = ea_ict_logit_loss(
                feats_n, lbls, head, mean_shift, factors_use, beta_by_class, log_prior,
                alpha=float(cfg["alpha"]), tau=float(cfg["tau"]), decay=decay, scale=scale,
            )
            loss.backward()
            opt2.step()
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
        "tau": cfg["tau"],
        "stage1": s1_metrics,
        "stage2": s2_metrics,
        "total_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.output, "result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
