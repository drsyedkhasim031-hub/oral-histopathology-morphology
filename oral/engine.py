from pathlib import Path
from io import BytesIO
import os, random, math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor, normalize
from PIL import Image, ImageFilter
from .color import rgb, medoid, perturb, geom, reinhard
from .morph import read_ids, targets
from .data import patient_batches
from .metrics import GRADE, DIAG
from .model import build
from .objective import objective


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_stats(f, grid, teacher):
    ref = medoid(f)
    mean = np.zeros((2, 8))
    sd = np.ones((2, 8))
    if teacher:
        # Online population variance, restricted to eligible fitting patches.
        count = np.zeros(2)
        m2 = np.zeros((2, 8))
        for path in f["mask"]:
            if not path:
                raise ValueError("Fitting patch missing scored teacher cache")
            t = targets(read_ids(path), grid)
            for j, n in enumerate((1, 9)):
                if t["n"] < n:
                    continue
                count[j] += 1
                v = t["desc"][j]
                delta = v - mean[j]
                mean[j] += delta / count[j]
                m2[j] += delta * (v - mean[j])
        sd = np.sqrt(m2 / np.maximum(count[:, None], 1))
        sd[sd < 1e-8] = 1.0
    return {"ref": ref.tolist(), "mean": mean.tolist(), "sd": sd.tolist(), "grid": grid}


def degrade(im, condition, g):
    if condition == "original":
        return im
    if condition in ("stain15", "stain30"):
        return perturb(
            im, g, span={"stain15": 0.15, "stain30": 0.30}[condition], blur=False
        )
    if condition in ("blur06", "blur12"):
        return np.asarray(
            Image.fromarray(im).filter(
                ImageFilter.GaussianBlur({"blur06": 0.6, "blur12": 1.2}[condition])
            )
        )
    if condition == "jpeg70":
        io = BytesIO()
        Image.fromarray(im).save(io, "JPEG", quality=70)
        io.seek(0)
        with Image.open(io) as pic:
            return np.asarray(pic.convert("RGB"))
    raise ValueError(condition)


class Patches(Dataset):
    def __init__(
        self,
        f,
        stats,
        model,
        seed,
        train=False,
        teacher=False,
        ab="full",
        condition="original",
    ):
        self.f = f.reset_index(drop=True)
        self.stats = stats
        self.transform = getattr(model, "transform", None)
        self.train = train
        self.teacher = teacher
        self.ab = ab
        self.g = np.random.default_rng(seed)
        self.seed = seed
        self.condition = condition

    def tensor(self, im):
        if self.transform:
            return self.transform(Image.fromarray(im))
        return normalize(
            to_tensor(np.array(im, copy=True)),
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        )

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        row = self.f.iloc[i]
        s = self.stats
        im = reinhard(rgb(row.path), s["ref"])
        if not self.train:
            return self.tensor(
                degrade(im, self.condition, np.random.default_rng(self.seed + i))
            )
        h, v = self.g.random(2) < 0.5
        k = int(self.g.integers(4))
        im = geom(im, h, v, k)
        views = [
            self.tensor(perturb(im, self.g, span=0 if self.ab == "no_stain" else 0.15))
            for _ in range(2)
        ]
        t = {}
        if self.teacher:
            t = targets(geom(read_ids(row["mask"]), h, v, k), s["grid"])
            t["desc"] = ((t["desc"] - s["mean"]) / s["sd"]).astype("f")
        return views, DIAG[row.label], GRADE.get(row.label, -1), t


def train(f, cfg, device, pre=True):
    seed = cfg["seed"]
    seed_all(seed)
    model = build(
        cfg["model"], pre, cfg["queries"], cfg["depth"], cfg["ab"], cfg.get("conch")
    ).to(device)
    teacher = cfg["model"] == "proposed" and cfg["ab"] != "no_teacher"
    s = fit_stats(f, cfg["grid"], teacher)
    data = Patches(f, s, model, seed, True, teacher, cfg["ab"])
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = 1e-4 if name.startswith("body.") else cfg["lr"]
        wd = 0.05 if p.ndim > 1 and not name.endswith(".bias") else 0.0
        groups.setdefault((lr, wd), []).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": pars, "lr": lr, "initial_lr": lr, "weight_decay": wd}
            for (lr, wd), pars in groups.items()
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    steps = cfg["steps"]
    batch = cfg["batch"]
    acc = cfg["accumulate"]
    if steps < 1 or steps % acc:
        raise ValueError(
            "Microsteps per epoch must be a positive multiple of accumulation"
        )
    if cfg["epochs"] < 1 or cfg["epochs"] > 60:
        raise ValueError("Epochs must be in [1,60]")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for e in range(cfg["epochs"]):
        model.train()
        opt.zero_grad(set_to_none=True)
        loader = DataLoader(
            data, batch_sampler=patient_batches(f, batch, steps, seed + e)
        )
        for i, (views, d, g, t) in enumerate(loader):
            epoch = e + (i + 1) / steps
            factor = (
                epoch / 5
                if epoch <= 5
                else 0.01 + 0.99 * (1 + math.cos(math.pi * (epoch - 5) / 55)) / 2
            )
            for pg in opt.param_groups:
                pg["lr"] = pg["initial_lr"] * factor
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                o = model(torch.cat(views).to(device), aux=teacher)
            loss = objective(
                o,
                d.to(device),
                g.to(device),
                {k: v.to(device) for k, v in t.items()},
                cfg["ab"],
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            (loss / acc).backward()
            if (i + 1) % acc == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
    return model, s


@torch.inference_mode()
def predict(model, f, stats, device, batch, condition="original", seed=0):
    model.eval()
    ds = Patches(f, stats, model, seed, condition=condition)
    d = []
    g = []
    for x in DataLoader(ds, batch_size=batch, shuffle=False):
        o = model(x.to(device))
        d.extend(o["diag"].softmax(1).cpu().tolist())
        if "grade" in o:
            g.extend(o["grade"].cpu().tolist())
    return np.array(d), np.array(g) if g else None


def save(path, model, cfg, stats, temperature):
    dest = Path(path)
    temp = dest.with_suffix(".tmp")
    torch.save(
        dict(
            state=model.state_dict(), config=cfg, stats=stats, temperature=temperature
        ),
        temp,
    )
    os.replace(temp, dest)


def restore(path, device, conch=None):
    record = torch.load(path, map_location="cpu", weights_only=True)
    cfg = record["config"]
    m = build(
        cfg["model"],
        False,
        cfg["queries"],
        cfg["depth"],
        cfg["ab"],
        conch or cfg.get("conch"),
    )
    m.load_state_dict(record["state"])
    return m.to(device).eval(), record
