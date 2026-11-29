from PIL import Image, ImageFilter
import numpy as np
from scipy.spatial.distance import cdist

M = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.072175],
        [0.0193339, 0.119192, 0.9503041],
    ]
)
WHITE = np.array([0.95047, 1.0, 1.08883])
DELTA = 6 / 29
STAINS = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])


def rgb(path):
    with Image.open(path) as im:
        if im.size != (512, 512):
            raise ValueError(f"Input geometry must be prepared explicitly: {path}")
        return np.asarray(im.convert("RGB"))


def lab(im):
    s = im.astype(np.float32) / 255
    s = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    t = s @ M.T / WHITE
    z = np.where(t > DELTA**3, np.cbrt(t), t / (3 * DELTA**2) + 4 / 29)
    x, y, k = np.moveaxis(z, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - k)], -1)


def fromlab(a):
    l, aa, b = np.moveaxis(a, -1, 0)
    y = (l + 16) / 116
    v = np.stack([y + aa / 500, y, y - b / 200], -1)
    v = np.where(v > DELTA, v**3, 3 * DELTA**2 * (v - 4 / 29)) * WHITE
    s = np.clip(v @ np.linalg.inv(M).T, 0, 1)
    return np.rint(
        255 * np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
    ).astype("uint8")


def signature(a):
    return np.r_[a.mean((0, 1)), a.std((0, 1))]


def medoid(f):
    # One image descriptor per parent image; sampled patches carry equal weight within image.
    sig = []
    for _, g in f.groupby(["patient", "image"], sort=True):
        sig.append(np.mean([signature(lab(rgb(p))) for p in g.path], axis=0))
    sig = np.array(sig)
    score = np.concatenate(
        [cdist(sig[i : i + 128], sig).sum(1) for i in range(0, len(sig), 128)]
    )
    return sig[score.argmin()]


def reinhard(img, ref):
    a = lab(img)
    s = signature(a)
    return fromlab((a - s[:3]) / np.maximum(s[3:], 1e-6) * ref[3:] + ref[:3])


def perturb(im, g, span=0.15, blur=True):
    out = im
    if span:
        od = -np.log((im.astype(float) + 1) / 256)
        factors = np.r_[g.uniform(1 - span, 1 + span, 2), 1.0]
        out = np.rint(
            np.clip(
                256
                * np.exp(
                    -np.clip((od @ np.linalg.inv(STAINS) * factors) @ STAINS, -3, 12)
                )
                - 1,
                0,
                255,
            )
        ).astype("uint8")
    if blur and g.random() < 0.10:
        out = np.asarray(
            Image.fromarray(out).filter(ImageFilter.GaussianBlur(g.uniform(0.1, 0.6)))
        )
    return out


def geom(a, h, v, k):
    if h:
        a = np.flip(a, 1)
    if v:
        a = np.flip(a, 0)
    return np.ascontiguousarray(np.rot90(a, k))
