"""Pool independently run outer folds only after matching each held-out roster."""

import argparse
from pathlib import Path
import pandas as pd
from .data import read_manifest, population
from .metrics import report
from .run import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "folds",
        type=Path,
        nargs=5,
        help="Five outer fold directories containing manifests and unit predictions",
    )
    a = ap.parse_args()
    f = read_manifest(a.manifest)
    expected = population(f[f.cohort == "ORCHID"])
    results = []
    for fold in a.folds:
        roster = pd.read_csv(
            fold / "manifest_ORCHID.csv", dtype=str, keep_default_na=False
        )[["patient", "label"]].drop_duplicates()
        u = pd.read_csv(
            fold / "units_ORCHID.csv", dtype={"patient": str}, keep_default_na=False
        )
        if sorted(map(tuple, roster.values)) != sorted(
            map(tuple, u[["patient", "label"]].values)
        ):
            raise ValueError("Fold roster mismatch")
        results.append(u)
    data = pd.concat(results)
    if sorted(map(tuple, expected.values)) != sorted(
        map(tuple, data[["patient", "label"]].values)
    ):
        raise ValueError("Pooled roster mismatch")
    a.out.mkdir(parents=True, exist_ok=False)
    data.to_csv(a.out / "oof.csv", index=False)
    write_json(a.out / "metrics.json", report(data, "ORCHID"))


if __name__ == "__main__":
    main()
