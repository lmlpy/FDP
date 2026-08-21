import torch.nn.functional as F


def cosine_loss(en, de, reduction='mean'):
    assert en.shape == de.shape, f"Shape mismatch: {en.shape} vs {de.shape}"

    bs, c, h, w = en.shape
    en_flat = en.view(bs, c, -1)
    de_flat = de.view(bs, c, -1)

    cosine_sim = F.cosine_similarity(en_flat, de_flat, dim=1)
    cosine_dist = 1 - cosine_sim

    if reduction == 'mean':
        return cosine_dist.mean()
    elif reduction == 'sum':
        return cosine_dist.sum()
    return cosine_dist

def focal_loss(inputs, targets, alpha=-1, gamma=4, reduction='mean'):
    inputs, targets = inputs.float(), targets.float()
    ce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
    p_t = inputs * targets + (1 - inputs) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == 'mean':
        loss = loss.mean()
    elif reduction == 'sum':
        loss = loss.sum()

    return loss

def l1_loss(inputs, targets, reduction='mean'):
    return F.l1_loss(inputs, targets, reduction=reduction)