"""Percentile bootstrap of fixed predictions with patient as the resampling unit."""

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from .metrics import report


def cluster_interval(frame, cohort, endpoint, metric, reps, seed):
    records = [v for _, v in frame.groupby("patient", sort=True)]
    if not records or reps < 2:
        raise ValueError("Need patients and replicates")
    base = report(frame, cohort)[endpoint][metric]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        draw = rng.integers(len(records), size=len(records))
        replica = pd.concat([records[i] for i in draw], ignore_index=True)
        v = report(replica, cohort).get(endpoint, {}).get(metric)
        if v is not None and np.isscalar(v):
            vals.append(v)
    if not vals:
        raise ValueError("No valid bootstrap replicates")
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return dict(
        estimate=base,
        lower=float(lo),
        upper=float(hi),
        n_valid=len(vals),
        repetitions=reps,
        seed=seed,
        clusters=len(records),
        method="unstratified patient percentile; fixed predictions",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--metric", default="accuracy")
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    f = pd.read_csv(a.file, dtype={"patient": str}, keep_default_na=False)
    if f.cohort.nunique() != 1:
        raise ValueError("Use one cohort and one evaluation unit per file")
    if a.endpoint in ("conditional_grade", "diagnosis_and_grade"):
        f = f[f.label.isin(["WD", "MD", "PD"])]
    print(
        json.dumps(
            cluster_interval(f, f.cohort.iloc[0], a.endpoint, a.metric, a.reps, a.seed),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
