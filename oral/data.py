from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

FINE = ("Normal", "OSMF", "WD", "MD", "PD")
LABELS = {
    "ORCHID": FINE,
    "Rahman": ("Normal", "OSCC"),
    "NDB-UFES": ("Leukoplakia", "OSCC"),
    "Multi-OSCC": ("WD", "MD", "PD"),
}
KEY = ["cohort", "patient", "image", "patch"]


def validate(frame):
    f = frame.copy().fillna("").reset_index(drop=True)
    for col in KEY + ["label", "path"]:
        if col not in f or f[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing or empty {col}")
    for col in ("lesion", "mag", "region", "mask"):
        if col not in f:
            f[col] = ""
    if f.empty or f.duplicated(KEY).any() or f.duplicated(["cohort", "path"]).any():
        raise ValueError(
            "Empty manifest, duplicate patch identity or repeated file path"
        )
    for name, group in f.groupby("cohort"):
        if name not in LABELS or not set(group.label) <= set(LABELS[name]):
            raise ValueError(f"Unsupported reference label in {name}")
        unit = ["patient", "lesion"] if name == "NDB-UFES" else ["patient"]
        if name == "NDB-UFES" and (group.lesion == "").any():
            raise ValueError("Missing lesion identifier")
        if group.groupby(unit).label.nunique().max() > 1:
            raise ValueError("Inconsistent unit labels")
        if group.groupby(["patient", "image"]).lesion.nunique().max() > 1:
            raise ValueError("Ambiguous image-to-lesion mapping")
        if name == "Multi-OSCC":
            imgs = group[["patient", "image", "mag", "region"]].drop_duplicates()
            expected = {
                (m, r) for m in ("200", "400", "1000") for r in ("core", "edge")
            }
            for _, v in imgs.groupby("patient"):
                if (
                    len(v) != 6
                    or v.image.nunique() != 6
                    or set(zip(v.mag.astype(str), v.region)) != expected
                ):
                    raise ValueError(
                        "Expected six identified core/edge views per patient"
                    )
    return f


def read_manifest(path):
    f = validate(pd.read_csv(path, dtype=str, keep_default_na=False))
    root = Path(path).resolve().parent
    for key in ("path", "mask"):
        f[key] = f[key].map(lambda v: str((root / v).resolve()) if v else "")
    if f.duplicated(["cohort", "path"]).any():
        raise ValueError("Aliased image paths")
    return f


def subset(f, p):
    return f[f.patient.isin(p)].reset_index(drop=True)


def population(f):
    if set(f.cohort) != {"ORCHID"}:
        raise ValueError("Only ORCHID can enter fitting")
    return (
        f[["patient", "label"]]
        .drop_duplicates()
        .sort_values("patient")
        .reset_index(drop=True)
    )


def splits(f, seed):
    p = population(f)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    for i, (remain, test) in enumerate(cv.split(p, p.label)):
        r = p.iloc[remain]
        inner = StratifiedShuffleSplit(
            1, test_size=len(p) // 10, random_state=seed + i + 1
        )
        fit, cal = next(inner.split(r, r.label))
        yield (
            subset(f, r.iloc[fit].patient),
            subset(f, r.iloc[cal].patient),
            subset(f, p.iloc[test].patient),
        )


def inner_splits(f, seed):
    p = population(f)
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(p, p.label):
        yield subset(f, p.iloc[a].patient), subset(f, p.iloc[b].patient)


def external_fit(f, seed):
    p = population(f)
    a, b = next(
        StratifiedShuffleSplit(1, test_size=0.10, random_state=seed).split(p, p.label)
    )
    return subset(f, p.iloc[a].patient), subset(f, p.iloc[b].patient)


def patient_batches(f, batch, steps, seed):
    rng = np.random.default_rng(seed)
    pool = [
        [v.index.to_numpy() for _, v in g.groupby("image")]
        for _, g in f.reset_index(drop=True).groupby("patient")
    ]
    for _ in range(steps):
        ids = []
        for _ in range(batch):
            images = pool[rng.integers(len(pool))]
            ids.append(int(rng.choice(images[rng.integers(len(images))])))
        yield ids


def within_image_mean(f, cols):
    return f.groupby(
        ["cohort", "patient", "lesion", "image", "label"], sort=False, as_index=False
    )[cols].mean()
