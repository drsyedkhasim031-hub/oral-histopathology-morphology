"""Generate disposable artificial patches for interface tests, with no biological interpretation."""

from pathlib import Path
import argparse
import numpy as np, pandas as pd
from PIL import Image
from oral.data import FINE


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    rng = np.random.default_rng(3721)
    ids = np.zeros((512, 512), int)
    for i in range(9):
        ids[24 + i * 20 : 33 + i * 20, 31:41] = i + 1
    np.savez(root / "m.npz", ids=ids, scores=np.ones(10))

    def add(cohort, patient, label, view, mag="", region="", lesion=""):
        name = f"img{len(rows):03d}.png"
        pixels = np.repeat(
            np.repeat(rng.integers(40, 230, (32, 32, 3), dtype=np.uint8), 16, 0), 16, 1
        )
        Image.fromarray(pixels).save(root / name)
        rows.append(
            dict(
                cohort=cohort,
                patient=patient,
                image=view,
                patch="p",
                label=label,
                path=name,
                mag=mag,
                region=region,
                lesion=lesion,
                mask="m.npz" if cohort == "ORCHID" else "",
            )
        )

    for label in FINE:
        for i in range(10):
            add("ORCHID", f"fake{label}{i}", label, "a")
    for k, label in enumerate(["Normal", "OSCC"]):
        add("Rahman", f"fakeR{k}", label, "a")
    for k, label in enumerate(["Leukoplakia", "OSCC"]):
        add("NDB-UFES", "fakeN", label, f"i{k}", lesion=f"L{k}")
    for k, label in enumerate(["WD", "MD", "PD"]):
        for m in ["200", "400", "1000"]:
            for r in ["core", "edge"]:
                add("Multi-OSCC", f"fakeM{k}", label, m + r, m, r)
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    generate(p.parse_args().directory)
