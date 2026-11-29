import torch
from torch import nn
from torchvision import models
from torchvision.ops import FeaturePyramidNetwork
from collections import OrderedDict

NAMES = (
    "proposed",
    "resnet50",
    "densenet121",
    "efficientnet_v2_s",
    "swin_t",
    "convnext_tiny",
    "convnext_fpn",
    "conch",
)
ABLATIONS = (
    "full",
    "no_teacher",
    "no_fpn_loss",
    "no_anchors",
    "no_nuclear",
    "no_spatial",
    "no_relation",
    "untyped",
    "uniform",
    "softmax_grade",
    "no_stain",
)


def trunk(pre):
    return models.convnext_tiny(
        weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pre else None,
        stochastic_depth_prob=0.10,
    ).features


def levels(body, x):
    fs = []
    for i, layer in enumerate(body):
        x = layer(x)
        if i % 2:
            fs.append(x)
    return fs


def pyramid(fpn, fs):
    return fpn(OrderedDict((str(i), v) for i, v in enumerate(fs)))


def avg(x):
    return x.flatten(2).mean(2)


class Family(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n, 256) * 0.02)
        self.attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.gate = nn.Linear(512, 2)
        self.ln = nn.LayerNorm(256)

    def forward(self, scales, global_token, uniform):
        q = self.query.unsqueeze(0).expand(len(global_token), -1, -1)
        ctx = global_token[:, None, :].expand_as(q)
        w = self.gate(torch.cat([q, ctx], -1)).softmax(-1)
        if uniform:
            w = torch.full_like(w, 0.5)
        retrieved = [self.attn(q, t, t, need_weights=False)[0] for t in scales]
        return self.ln(
            q + sum(w[:, :, i, None] * v for i, v in enumerate(retrieved))
        ), w


class Proposed(nn.Module):
    def __init__(self, pre=True, n=8, depth=2, ab="full"):
        super().__init__()
        if ab not in ABLATIONS or n < 1 or depth < 1:
            raise ValueError("Invalid architecture")
        self.ab = ab
        self.body = trunk(pre)
        cs = [96, 192, 384, 768]
        self.proj = nn.ModuleList(nn.Conv2d(c, 256, 1) for c in cs)
        self.global_proj = nn.Linear(768, 256)
        self.families = nn.ModuleList(
            [Family(2 * n)] if ab == "untyped" else [Family(n), Family(n)]
        )
        self.relation = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                256, 8, 1024, 0.1, activation="gelu", batch_first=True, norm_first=True
            ),
            depth,
        )
        self.diag = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 3))
        self.grade = nn.Linear(256, 3 if ab == "softmax_grade" else 2)
        self.fpn = FeaturePyramidNetwork(cs, 128)
        self.maps = nn.Conv2d(128, 3, 1)
        self.anchor = nn.ModuleList(nn.Linear(256, 8) for _ in range(2))

    def forward(self, x, aux=False):
        fs = levels(self.body, x)
        g = self.global_proj(avg(fs[-1]))
        tok = [p(f).flatten(2).transpose(1, 2) for p, f in zip(self.proj, fs)]
        us = []
        anchors = {}
        weights = {}
        for i, fam in enumerate(self.families):
            if self.ab == ("no_nuclear", "no_spatial")[i]:
                continue
            # Untyped bank: identical stage access and no family-specific descriptor supervision.
            inputs = (
                (torch.cat(tok[:2], 1), tok[2])
                if self.ab == "untyped"
                else tok[i : i + 2]
            )
            u, w = fam(inputs, g, self.ab == "uniform")
            us.append(u)
            weights[i] = w
            if aux and self.ab not in ("no_teacher", "no_anchors", "untyped"):
                anchors[i] = self.anchor[i](u.mean(1))
        z = torch.cat([g[:, None], *us], 1)
        if self.ab != "no_relation":
            z = self.relation(z)
        z = z.mean(1)
        raw = self.grade(z).float()
        if self.ab == "softmax_grade":
            gp = raw.softmax(1)
            q = torch.stack([gp[:, 1:].sum(1), gp[:, 2]], 1)
        else:
            q1 = raw[:, 0].sigmoid()
            q2 = q1 * raw[:, 1].sigmoid()
            q = torch.stack([q1, q2], 1)
            gp = torch.stack([1 - q1, q1 - q2, q2], 1)
        maps = None
        if aux and self.ab not in ("no_teacher", "no_fpn_loss"):
            maps = self.maps(pyramid(self.fpn, fs)["0"]).float()
        return dict(
            diag=self.diag(z).float(),
            grade=gp,
            q=q,
            anchors=anchors,
            maps=maps,
            weights=weights,
        )


class Diagnostic(nn.Module):
    def __init__(self, name, pre, checkpoint=None):
        super().__init__()
        self.name = name
        if name == "convnext_fpn":
            self.body = trunk(pre)
            self.fpn = FeaturePyramidNetwork([96, 192, 384, 768], 128)
            dim = 512
        elif name == "conch":
            from conch.open_clip_custom import create_model_from_pretrained

            if not checkpoint:
                raise ValueError("Supply an authorised local CONCH checkpoint")
            self.body, self.transform = create_model_from_pretrained(
                "conch_ViT-B-16", checkpoint_path=checkpoint
            )
            self.body.requires_grad_(False).eval()
            from PIL import Image

            with torch.no_grad():
                z = self.body.encode_image(
                    self.transform(Image.new("RGB", (512, 512)))[None],
                    proj_contrast=False,
                    normalize=False,
                )
            dim = z.shape[-1]
        else:
            f = getattr(models, name)
            self.body = f(weights=models.get_model_weights(f).DEFAULT if pre else None)
            if name == "resnet50":
                dim = self.body.fc.in_features
                self.body.fc = nn.Identity()
            elif name == "swin_t":
                dim = self.body.head.in_features
                self.body.head = nn.Identity()
            elif name == "densenet121":
                dim = self.body.classifier.in_features
                self.body.classifier = nn.Identity()
            else:
                dim = self.body.classifier[-1].in_features
                self.body.classifier[-1] = nn.Identity()
        self.diag = nn.Linear(dim, 3)

    def forward(self, x, aux=False):
        if self.name == "conch":
            self.body.eval()
            with torch.no_grad():
                z = self.body.encode_image(x, proj_contrast=False, normalize=False)
        elif self.name == "convnext_fpn":
            z = torch.cat(
                [avg(v) for v in pyramid(self.fpn, levels(self.body, x)).values()], 1
            )
        else:
            z = self.body(x)
        return {"diag": self.diag(z).float()}


def build(name, pre, n=8, depth=2, ab="full", checkpoint=None):
    if name not in NAMES:
        raise ValueError(name)
    return (
        Proposed(pre, n, depth, ab)
        if name == "proposed"
        else Diagnostic(name, pre, checkpoint)
    )
