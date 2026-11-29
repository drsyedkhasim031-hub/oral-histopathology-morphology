"""Offline AMG adapter; use only on authorised fitting ORCHID patches."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
from .data import read_manifest


def main():
    ap = argparse.ArgumentParser()
    for k in ("manifest", "checkpoint", "sha256", "output", "backbone"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--points", type=int, default=32)
    ap.add_argument("--stability", type=float, default=0.95)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    f = read_manifest(a.manifest)
    if set(f.cohort) != {"ORCHID"}:
        raise ValueError("Input must be a fitting-only manifest")
    with open(a.checkpoint, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != a.sha256:
            raise ValueError("Wrong teacher checkpoint")
    from micro_sam.util import get_sam_model
    from segment_anything import SamAutomaticMaskGenerator
    import torch

    predictor = get_sam_model(
        model_type=a.backbone, checkpoint_path=a.checkpoint, device=a.device
    )
    generator = SamAutomaticMaskGenerator(
        predictor.model.eval(),
        points_per_side=a.points,
        pred_iou_thresh=0.80,
        stability_score_thresh=a.stability,
        min_mask_region_area=0,
    )
    root = Path(a.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    paths = []
    for i, row in f.iterrows():
        with Image.open(row.path) as image:
            if image.size != (512, 512):
                raise ValueError("Expected prepared 512-square patch")
            with torch.inference_mode():
                masks = generator.generate(np.asarray(image.convert("RGB")))
        ids = np.zeros((512, 512), np.int32)
        scores = [0.0]
        for m in sorted(masks, key=lambda v: -v["predicted_iou"]):
            pix = m["segmentation"] & (ids == 0)
            if m["predicted_iou"] > 0.8 and pix.sum() >= 16:
                ids[pix] = len(scores)
                scores.append(min(1.0, float(m["predicted_iou"])))
        path = root / f"{i:08d}.npz"
        np.savez_compressed(path, ids=ids, scores=np.array(scores))
        paths.append(str(path))
    f["mask"] = paths
    f.to_csv(root / "fitting.csv", index=False)
    (root / "teacher.json").write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    main()
