"""Core EA-ICT algorithm (Algorithm 1, Eqs. 2-16): class statistics extraction,
hard-threshold reference retrieval, additive covariance transfer, and closed-form
effective-number-weighted cross-entropy loss."""

import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_class_statistics(encoder, head, loader, num_classes: int, rank: int, device):
    """Extract Stage-1 empirical class means, rank-r covariance factors, and normalized class entropies (Eqs. 2-6)."""
    encoder.eval()
    head.eval()
    fs, ys, ents = [], [], []
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        feats = encoder(imgs).float()
        probs = head(feats).float().softmax(1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(1)
        fs.append(feats.cpu())
        ys.append(torch.as_tensor(lbls, dtype=torch.long))
        ents.append(ent.cpu())

    tf, tl, te = torch.cat(fs), torch.cat(ys), torch.cat(ents)
    feat_dim = tf.shape[1]
    means = torch.zeros(num_classes, feat_dim)
    factors = torch.zeros(num_classes, feat_dim, rank)
    raw_ent = torch.zeros(num_classes)

    for c in range(num_classes):
        Xc = tf[tl == c]
        means[c] = Xc.mean(0)
        raw_ent[c] = te[tl == c].mean()
        if len(Xc) > 1:
            _, S, Vh = torch.linalg.svd(Xc - means[c], full_matrices=False)
            q = min(rank, len(Xc) - 1, feat_dim)
            factors[c, :, :q] = Vh[:q].t() * (S[:q] / math.sqrt(len(Xc) - 1))

    u_vec = (raw_ent - raw_ent.min()) / (raw_ent.max() - raw_ent.min()).clamp_min(1e-8)
    return means, factors, u_vec


@torch.no_grad()
def build_covariance_transfer(
    means: torch.Tensor,
    factors: torch.Tensor,
    counts: list[int],
    n_min: int,
    cov_k: int = 5,
    lambda_tr: float = 1.0,
    rank: int = 64,
):
    """Hard-threshold reference retrieval (n_h >= n_min) and additive covariance transfer
    for covariance-scarce classes (n_c < n_min), with mu_r=0 and Sigma_u=Sigma_c for c in R (Eqs. 7-9)."""
    cnt_t = torch.tensor(counts, dtype=torch.long)
    refs = (cnt_t >= n_min).nonzero(as_tuple=False).flatten()
    if len(refs) == 0:
        raise ValueError(f"No reference classes satisfy n_c >= n_min ({n_min}).")

    traces = factors.square().sum((1, 2))
    dist = torch.cdist(means, means[refs]) + lambda_tr * (traces[:, None] - traces[refs][None, :]).abs()
    k = min(cov_k, len(refs))
    vals, order = torch.topk(dist, k=k, dim=1, largest=False)
    sel = refs[order]
    weights = torch.softmax(-vals, dim=1)
    ref_mean = torch.einsum("ck,ckd->cd", weights, means[sel])

    sparse = cnt_t < n_min
    mean_shift = torch.zeros_like(means)
    mean_shift[sparse] = ref_mean[sparse] - means[sparse]
    factors_use = factors.clone()

    for c in sparse.nonzero(as_tuple=False).flatten().tolist():
        pieces = [factors[c]]
        for j in range(k):
            pieces.append(factors[sel[c, j]] * weights[c, j].sqrt())
        U, S, _ = torch.linalg.svd(torch.cat(pieces, dim=1), full_matrices=False)
        q = min(rank, len(S))
        factors_use[c].zero_()
        factors_use[c, :, :q] = U[:, :q] * S[:q]

    return mean_shift, factors_use, int(len(refs)), int(k)


def effective_number_weights(counts: list[int], eta: float, device):
    """Effective-number class weights rho_c proportional to (1 - eta) / (1 - eta^{n_c}) (Eq. 16)."""
    if eta <= 0.0:
        return torch.ones(len(counts), dtype=torch.float32, device=device)
    c = torch.as_tensor(counts, dtype=torch.float32, device=device)
    w = (1.0 - eta) / (1.0 - torch.pow(eta, c)).clamp_min(1e-12)
    return w / w.mean()


def ea_ict_logit_loss(
    feats: torch.Tensor,
    labels: torch.Tensor,
    head,
    mean_shift: torch.Tensor,
    factors_use: torch.Tensor,
    beta_by_class: torch.Tensor,
    cls_weights: torch.Tensor,
    alpha: float,
    decay: float,
):
    """Closed-form augmented logit objective with effective-number-weighted cross-entropy (Eqs. 12-16)."""
    logits = head(feats)
    W = head.weight
    wy = W[labels]
    diff = W.unsqueeze(0) - wy.unsqueeze(1)
    m_term = torch.einsum("bcd,bd->bc", diff, mean_shift[labels])
    proj = torch.einsum("bcd,bdr->bcr", diff, factors_use[labels])
    v_term = proj.square().sum(2)

    aug_logits = logits + alpha * decay * m_term + 0.5 * beta_by_class[labels, None] * decay * v_term
    return F.cross_entropy(aug_logits, labels, weight=cls_weights)
