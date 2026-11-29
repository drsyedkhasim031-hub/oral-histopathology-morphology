import argparse, json
import pandas as pd
from .metrics import paired


def load(path):
    f = pd.read_csv(path, dtype={"patient": str}, keep_default_na=False)
    if set(f.cohort) != {"ORCHID"} or f.patient.duplicated().any():
        raise ValueError("Expected unique ORCHID patients")
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("comparators", nargs="+", help="NAME=OOF.csv")
    a = p.parse_args()
    models = {}
    for spec in a.comparators:
        k, path = spec.split("=", 1)
        if k in models:
            raise ValueError("Duplicate comparator")
        models[k] = load(path)
    print(json.dumps(paired(models, load(a.reference)), indent=2))


if __name__ == "__main__":
    main()
