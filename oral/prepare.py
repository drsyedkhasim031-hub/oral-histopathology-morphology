"""Create private prepared patches from a curated source-unit inventory."""

import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from PIL import Image
from .data import KEY, validate, read_manifest


def identity(parts):
    return hashlib.sha256(
        json.dumps(list(parts), ensure_ascii=True).encode()
    ).hexdigest()[:32]


def origins(length, stride):
    if length < 512:
        raise ValueError(
            "A native dimension is smaller than 512; choose an explicit resize policy"
        )
    return sorted(set([*range(0, length - 511, stride), length - 512]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["images", "attach-masks"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache-manifest", type=Path)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if a.mode == "attach-masks":
        f = read_manifest(a.manifest)
        cache = read_manifest(a.cache_manifest)
        cols = KEY + ["label", "path"]
        if cache["mask"].eq("").any() or not set(cache.cohort) == {"ORCHID"}:
            raise ValueError("Invalid scored cache index")
        match = f[cols].merge(cache[cols], on=cols, validate="one_to_one")
        if len(match) != len(cache):
            raise ValueError("Cache labels, paths or keys disagree")
        m = f.merge(
            cache[cols + ["mask"]].rename(columns={"mask": "new"}),
            on=cols,
            how="left",
            validate="one_to_one",
        )
        m["mask"] = m.new.fillna(m["mask"])
        m.drop(columns="new").to_csv(out / "manifest.csv", index=False)
        return
    src = pd.read_csv(a.manifest, dtype=str, keep_default_na=False)
    rows = []
    required = set(KEY + ["path", "label", "policy"])
    if not required <= set(src):
        raise ValueError(f"Missing columns {required - set(src)}")
    for _, r in src.iterrows():
        original = (a.manifest.resolve().parent / r.path).resolve()
        with Image.open(original) as source:
            im = source.convert("RGB")
        pol = r.policy
        if pol == "supplied":
            if im.size != (512, 512):
                raise ValueError("Supplied input must be 512 × 512")
            coords = [(0, 0)]
        elif pol == "tile":
            stride = int(r["stride"])
            if not 1 <= stride <= 512:
                raise ValueError("Invalid stride")
            coords = [
                (x, y)
                for y in origins(im.height, stride)
                for x in origins(im.width, stride)
            ]
        elif pol == "resize":
            coords = [(0, 0)]
        else:
            raise ValueError(pol)
        for x, y in coords:
            row = r.to_dict()
            if r.cohort == "Multi-OSCC":
                row["label"] = {"0": "WD", "1": "MD", "2": "PD"}.get(r.label, r.label)
            if pol == "tile":
                row["patch"] = f"{r.patch}-{x}-{y}"
            key = identity(row[k] for k in KEY)
            target = out / (key + ".png")
            if target.exists():
                raise ValueError("Duplicate source identity")
            patch = im.crop((x, y, x + 512, y + 512)) if pol == "tile" else im
            if pol == "resize":
                patch = im.resize((512, 512), Image.Resampling.BILINEAR)
            patch.save(target)
            row.update(
                path=target.name,
                source_width=im.width,
                source_height=im.height,
                left=x,
                top=y,
            )
            rows.append(row)
    validate(pd.DataFrame(rows)).to_csv(out / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
