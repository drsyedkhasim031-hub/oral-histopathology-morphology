"""Run from the repository root with python -m oral.run."""

import argparse, json, platform, importlib.metadata as meta
from pathlib import Path
import pandas as pd
import torch
from .data import read_manifest, splits, inner_splits, external_fit, population
from .metrics import (
    D,
    G,
    DIAG,
    aggregate,
    calibrated,
    fit_temperature,
    nll,
    report,
    paired,
)
from .engine import train, predict, save, restore
from .model import NAMES, ABLATIONS

H = [
    (4, 1, 0.0001),
    (4, 2, 0.0003),
    (8, 2, 0.0003),
    (16, 2, 0.0003),
    (8, 2, 0.001),
    (8, 4, 0.0003),
]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def candidates(c, search, durations):
    if not search:
        return [c]
    options = (
        H
        if c["model"] == "proposed"
        else [(8, 2, lr) for lr in (0.0001, 0.0003, 0.001)]
    )
    return [
        dict(c, queries=q, depth=d, lr=lr, epochs=e)
        for q, d, lr in options
        for e in durations
    ]


def choose(f, base, a, dev, out):
    options = candidates(base, a.search, a.durations)
    if len(options) == 1:
        return options[0]
    results = []
    for idx, cfg in enumerate(options):
        losses = []
        kappas = []
        for fit, val in inner_splits(f, base["seed"]):
            model, s = train(fit, cfg, dev, not a.offline_random)
            u = aggregate(val, *predict(model, val, s, dev, cfg["batch"]))
            losses.append(nll(u[D].to_numpy(), val_y(u)))
            if set(G) <= set(u):
                k = report(u, "ORCHID")["conditional_grade"]["qwk"]
                if k is not None:
                    kappas.append(k)
            del model
        results.append(
            dict(
                index=idx,
                config=cfg,
                mean_nll=sum(losses) / len(losses),
                qwk=sum(kappas) / len(kappas) if kappas else None,
            )
        )
    write_json(out / "inner_selection.json", results)
    best = min(
        results,
        key=lambda r: (
            r["mean_nll"],
            -(r["qwk"] if r["qwk"] is not None else -2),
            r["index"],
        ),
    )
    return options[best["index"]]


def val_y(u):
    return u.label.map(DIAG).to_numpy()


def scored(f, model, s, t, dev, cfg, condition="original", field=False):
    u = aggregate(
        f, *predict(model, f, s, dev, cfg["batch"], condition, cfg["seed"]), field=field
    )
    u[D] = calibrated(u[D].to_numpy(), t)
    return u


def fit_task(f, cal, tests, base, a, dev, out, scope):
    out.mkdir(parents=True, exist_ok=False)
    for key, v in [("fit", f), ("calibration", cal), *tests.items()]:
        v.to_csv(out / f"manifest_{key}.csv", index=False)
    cfg = choose(f, base, a, dev, out)
    model, s = train(f, cfg, dev, not a.offline_random)
    u = aggregate(cal, *predict(model, cal, s, dev, cfg["batch"]))
    t = fit_temperature(u[D].to_numpy(), val_y(u))
    cfg = dict(cfg, scope=scope)
    save(out / "student.pt", model, cfg, s, t)
    packed = []
    for name, data in tests.items():
        d, g = predict(model, data, s, dev, cfg["batch"])
        patch = data[
            ["cohort", "patient", "lesion", "image", "patch", "label", "mag", "region"]
        ].copy()
        patch[D] = d
        if g is not None:
            patch[G] = g
        patch.to_csv(out / f"patch_{name}.csv", index=False)
        raw = aggregate(data, d, g)
        raw.to_csv(out / f"uncalibrated_{name}.csv", index=False)
        raw[D] = calibrated(raw[D].to_numpy(), t)
        raw.to_csv(out / f"units_{name}.csv", index=False)
        write_json(out / f"metrics_{name}.json", report(raw, name))
        packed.append(raw)
        if name == "Rahman":
            fields = aggregate(data, d, g, field=True)
            fields[D] = calibrated(fields[D].to_numpy(), t)
            fields.to_csv(out / "fields_Rahman.csv", index=False)
            write_json(out / "field_metrics_Rahman.json", report(fields, name))
    return packed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["validate", "split", "cv", "external", "score"])
    p.add_argument("--manifest")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=NAMES, default="proposed")
    p.add_argument("--ab", choices=ABLATIONS, default="full")
    p.add_argument("--conch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--grid", type=int, default=8)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--queries", type=int, default=8)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--search", action="store_true")
    p.add_argument("--durations", type=int, nargs="+", default=[40])
    p.add_argument("--fold", type=int, choices=range(1, 6))
    p.add_argument(
        "--offline-random", action="store_true", help="Synthetic smoke tests only"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--condition",
        choices=["original", "stain15", "stain30", "blur06", "blur12", "jpeg70"],
        default="original",
    )
    p.add_argument("--reference", type=Path)
    p.add_argument("--other", nargs="+", type=Path)
    a = p.parse_args()
    if a.command == "compare":
        if not a.reference or not a.other:
            p.error("Supply --reference and --other OOF CSV files")
        a.out.mkdir(parents=True, exist_ok=False)
        models = {str(k): pd.read_csv(k, dtype={"patient": str}) for k in a.other}
        write_json(
            a.out / "paired.json",
            paired(models, pd.read_csv(a.reference, dtype={"patient": str})),
        )
        return
    if not a.manifest:
        p.error("--manifest is required")
    allrows = read_manifest(a.manifest)
    dev = torch.device(a.device)
    internal = allrows[allrows.cohort == "ORCHID"].reset_index(drop=True)
    if a.command == "validate":
        for path in allrows.path:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        print(
            allrows.groupby("cohort").agg(
                patients=("patient", "nunique"), patches=("patch", "size")
            )
        )
        return
    if a.command == "score":
        if not a.checkpoint:
            p.error("Supply the fitted --checkpoint")
        m, r = restore(a.checkpoint, dev, a.conch)
        cfg = r["config"]
        if cfg["scope"] == "outer":
            registered = read_manifest(a.checkpoint.parent / "manifest_ORCHID.csv")
            keys = ["cohort", "patient", "lesion", "image", "patch", "label", "path"]
            if sorted(map(tuple, registered[keys].values)) != sorted(
                map(tuple, allrows[keys].values)
            ):
                p.error(
                    "Outer scoring requires exactly that fold's registered held-out manifest"
                )
        elif "ORCHID" in set(allrows.cohort):
            p.error("Source-only deployment scoring expects external data")
        a.out.mkdir(parents=True, exist_ok=False)
        for cohort, part in allrows.groupby("cohort"):
            if cohort == "Multi-OSCC" and cfg["model"] != "proposed":
                raise ValueError("Diagnostic-only comparator")
            u = scored(part, m, r["stats"], r["temperature"], dev, cfg, a.condition)
            u.to_csv(a.out / f"units_{cohort}.csv", index=False)
            write_json(a.out / f"metrics_{cohort}.json", report(u, cohort))
        return
    if a.command != "split" and (not a.steps or a.steps < 1):
        p.error("--steps is required; specify microsteps per epoch")
    if a.model != "proposed" and a.ab != "full":
        p.error("Ablations apply to the proposed model")
    if min(a.accumulate, a.batch, a.grid, a.queries, a.depth) < 1:
        p.error("Dimensions must be positive")
    if len(population(internal)) == 0:
        p.error("No ORCHID patients")
    a.out.mkdir(parents=True, exist_ok=False)
    cfg = {
        k: getattr(a, k)
        for k in (
            "model",
            "ab",
            "conch",
            "seed",
            "queries",
            "depth",
            "lr",
            "steps",
            "epochs",
            "accumulate",
            "grid",
            "batch",
        )
    }
    write_json(
        a.out / "environment.json",
        dict(
            python=platform.python_version(),
            device=str(dev),
            packages={
                k: meta.version(k)
                for k in (
                    "torch",
                    "torchvision",
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "pillow",
                )
            },
            random_init=a.offline_random,
            config=cfg,
        ),
    )
    if a.command == "external":
        f, cal = external_fit(internal, a.seed)
        tests = {
            name: v
            for name, v in allrows.groupby("cohort")
            if name != "ORCHID" and (name != "Multi-OSCC" or a.model == "proposed")
        }
        if not tests:
            p.error("External fitting/evaluation needs an eligible external cohort")
        fit_task(f, cal, tests, cfg, a, dev, a.out / "source", "external")
        return
    if a.command == "split":
        source, cal = external_fit(internal, a.seed)
        (a.out / "source").mkdir()
        source.to_csv(a.out / "source/fit.csv", index=False)
        cal.to_csv(a.out / "source/calibration.csv", index=False)
    pooled = []
    for i, (f, cal, te) in enumerate(splits(internal, a.seed), 1):
        if a.fold and i != a.fold:
            continue
        where = a.out / f"fold{i}"
        if a.command == "split":
            where.mkdir()
            for label, rows in [("fit", f), ("calibration", cal), ("test", te)]:
                rows.to_csv(where / f"{label}.csv", index=False)
        else:
            pooled += fit_task(f, cal, {"ORCHID": te}, cfg, a, dev, where, "outer")
    if pooled:
        u = pd.concat(pooled, ignore_index=True)
        if u.patient.duplicated().any():
            raise ValueError("Repeated outer-test patient")
        u.to_csv(a.out / "oof.csv", index=False)
        write_json(a.out / "metrics.json", report(u, "ORCHID"))


if __name__ == "__main__":
    main()
