"""Core EA-ICT components: class statistics extraction, reference retrieval,
implicit covariance transfer, and closed-form logit correction loss."""

import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_class_statistics(encoder, head, loader, num_classes: int, rank: int, device):
    """Extract normalized class means, exact SVD covariance factors, and normalized class entropies."""
    encoder.eval()
    head.eval()
    fs, ys, ents = [], [], []
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        feats = encoder(imgs).float()
        feats_n = F.normalize(feats, dim=1)
        probs = head(feats).float().softmax(1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(1)
        fs.append(feats_n.cpu())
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
    """Retrieve k nearest reference classes (n_c >= n_min) by mean+trace distance and
    construct continuous-shrinkage mean shifts and transferred covariance square-root factors."""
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

    shrink = (float(n_min) / (cnt_t.float() + float(n_min))).unsqueeze(1)
    mean_shift = shrink * (ref_mean - means)
    factors_use = factors.clone()

    for c in range(len(counts)):
        sc = float(shrink[c].item())
        pieces = [factors[c] * math.sqrt(max(0.0, 1.0 - sc))]
        for j in range(k):
            pieces.append(factors[sel[c, j]] * math.sqrt(sc * float(weights[c, j].item())))
        U, S, _ = torch.linalg.svd(torch.cat(pieces, dim=1), full_matrices=False)
        q = min(rank, len(S))
        factors_use[c].zero_()
        factors_use[c, :, :q] = U[:, :q] * S[:q]

    return mean_shift, factors_use, int(len(refs)), int(k)


def ea_ict_logit_loss(
    feats_n: torch.Tensor,
    labels: torch.Tensor,
    head,
    mean_shift: torch.Tensor,
    factors_use: torch.Tensor,
    beta_by_class: torch.Tensor,
    log_prior: torch.Tensor,
    alpha: float,
    tau: float,
    decay: float,
    scale: float = 20.0,
):
    """Closed-form EA-ICT augmented logit cross-entropy loss with norm-invariant covariance term."""
    W = head.weight
    logits = F.linear(feats_n, W, head.bias)
    diff = W.unsqueeze(0) - W[labels].unsqueeze(1)
    m_term = torch.einsum("bcd,bd->bc", diff, mean_shift[labels])
    proj = torch.einsum("bcd,bdr->bcr", diff, factors_use[labels])
    v_term = scale * (proj.square().sum(2) / diff.square().sum(2).clamp_min(1e-6))

    aug_logits = (
        logits
        + alpha * decay * m_term
        + 0.5 * beta_by_class[labels, None] * decay * v_term
        + tau * (log_prior.unsqueeze(0) - log_prior[labels].unsqueeze(1))
    )
    return F.cross_entropy(aug_logits, labels)
