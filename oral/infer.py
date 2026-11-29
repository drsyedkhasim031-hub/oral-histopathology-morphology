"""Unlabelled H&E inference; output patch probabilities before unit-level calibration."""

import argparse, json
import torch
from .engine import restore
from .color import rgb, reinhard
from torchvision.transforms.functional import normalize, to_tensor
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("image")
    p.add_argument("--conch")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    m, r = restore(a.checkpoint, device, a.conch)
    im = reinhard(rgb(a.image), r["stats"]["ref"])
    if hasattr(m, "transform"):
        x = m.transform(Image.fromarray(im))
    else:
        x = normalize(to_tensor(im), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    with torch.inference_mode():
        o = m(x[None].to(device))
    out = {
        "patch_diagnosis": dict(
            zip(("Normal", "OSMF", "OSCC"), o["diag"].softmax(1)[0].tolist())
        )
    }
    if "grade" in o:
        out["patch_grade_given_OSCC"] = dict(
            zip(("WD", "MD", "PD"), o["grade"][0].tolist())
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
