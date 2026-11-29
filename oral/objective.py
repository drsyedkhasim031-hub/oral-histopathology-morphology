import torch
from torch.nn import functional as F


def objective(o, d, g, t, ab):
    # Two view blocks, each in the same source-patch order.
    logits = o["diag"]
    y = d.repeat(2)
    loss = F.cross_entropy(logits, y)
    if "grade" not in o:
        return loss
    gy = g.repeat(2)
    ok = gy >= 0
    if ok.any():
        if ab == "softmax_grade":
            grade = F.nll_loss(o["grade"][ok].clamp_min(1e-7).log(), gy[ok])
        else:
            tar = torch.stack([gy[ok] >= 1, gy[ok] >= 2], 1).float()
            grade = F.binary_cross_entropy(o["q"][ok].clamp(1e-7, 1 - 1e-7), tar)
        loss = loss + 0.5 * grade
    p1, p2 = logits.softmax(1).chunk(2)
    mid = (p1 + p2) / 2
    js = (
        sum(
            (p * (p.clamp_min(1e-9).log() - mid.clamp_min(1e-9).log())).sum(1).mean()
            for p in (p1, p2)
        )
        / 2
    )
    loss = loss + 0.1 * js
    if ab == "no_teacher":
        return loss

    def both(key):
        a = t[key]
        return torch.cat([a, a], 0)

    if o["maps"] is not None:
        fg, den, dist = o["maps"].unbind(1)
        target = both("fg")
        mask = both("valid").bool()
        if mask.any():
            v = fg[mask]
            y = target[mask]
            pr = v.sigmoid()
            dice = 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1)
            loss = loss + 0.125 * (F.binary_cross_entropy_with_logits(v, y) + dice)
        y = both("density")
        count = both("n").float().clamp_min(1)[:, None, None]
        loss = loss + 0.1 * F.mse_loss(F.softplus(den) / count, y / count)
        m = target > 0
        if m.any():
            loss = loss + 0.1 * F.smooth_l1_loss(dist.sigmoid()[m], both("dist")[m])
    for i, pred in o["anchors"].items():
        eligible = both("n") >= (1, 9)[i]
        if eligible.any():
            loss = loss + 0.05 * F.smooth_l1_loss(
                pred[eligible].float(), both("desc")[eligible, i]
            )
    return loss
