import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, cohen_kappa_score
from .data import within_image_mean

D = ["d0", "d1", "d2"]
G = ["g0", "g1", "g2"]
DIAG = {"Normal": 0, "OSMF": 1, "WD": 2, "MD": 2, "PD": 2, "OSCC": 2}
GRADE = {"WD": 0, "MD": 1, "PD": 2}


def aggregate(frame, diagnosis, grade=None, field=False):
    f = frame.copy()
    if len(set(f.cohort)) != 1:
        raise ValueError("Aggregate one cohort at a time")

    def assign(cols, values):
        a = np.asarray(values)
        if (
            a.shape != (len(f), 3)
            or not np.isfinite(a).all()
            or (a < 0).any()
            or not np.allclose(a.sum(1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid probability vectors")
        f[cols] = a

    assign(D, diagnosis)
    cols = D
    if grade is not None:
        assign(G, grade)
        cols = D + G
    images = within_image_mean(f, cols)
    if field:
        return images
    unit = ["cohort", "patient", "label"]
    if f.cohort.iloc[0] == "NDB-UFES":
        unit.insert(2, "lesion")
    return images.groupby(unit, as_index=False, sort=False)[cols].mean()


def calibrated(p, t):
    if not 0.25 <= t <= 3:
        raise ValueError("Temperature out of range")
    return softmax(np.log(np.clip(p, 1e-12, 1)) / t, axis=1)


def nll(p, y):
    return float(
        -np.log(np.clip(p[np.arange(len(y)), np.asarray(y, int)], 1e-12, 1)).mean()
    )


def fit_temperature(p, y):
    fn = lambda t: nll(calibrated(p, t), y)
    m = minimize_scalar(fn, bounds=(0.25, 3), method="bounded")
    return float(min((0.25, m.x, 3.0), key=fn))


def scores(y, h, classes):
    m = confusion_matrix(y, h, labels=classes)
    d = m.diagonal()
    r = m.sum(1)
    c = m.sum(0)

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    rc = ratio(d, r)
    pc = ratio(d, c)
    f = ratio(2 * d, r + c)
    return dict(
        n=int(m.sum()),
        correct=int(d.sum()),
        accuracy=float(d.sum() / m.sum()),
        balanced_accuracy=float(rc[r > 0].mean()),
        macro_f1=float(f.mean()),
        macro_precision=float(pc.mean()),
        matrix=m.tolist(),
        precision=pc.tolist(),
        recall=rc.tolist(),
        f1=f.tolist(),
    )


def report(u, name):
    d = u[D].to_numpy()
    pred = d.argmax(1)
    r = {}
    labels = u.label
    if name in ("Rahman", "NDB-UFES"):
        y = (labels == "OSCC").astype(int)
        binary = scores(y, (d[:, 2] >= 0.5).astype(int), [0, 1])
        tn, fp = binary["matrix"][0]
        fn, tp = binary["matrix"][1]
        binary.update(
            sensitivity=tp / (tp + fn) if tp + fn else None,
            specificity=tn / (tn + fp) if tn + fp else None,
            ppv=tp / (tp + fp) if tp + fp else None,
            npv=tn / (tn + fn) if tn + fn else None,
            positive_f1=binary["f1"][1],
        )
        return {"binary": binary}
    if name == "ORCHID":
        y = labels.map(DIAG).to_numpy()
        r["diagnosis"] = scores(y, pred, [0, 1, 2])
        conf = d.max(1)
        correct = pred == y
        ece = 0.0
        for i in np.unique(np.minimum((conf * 10).astype(int), 9)):
            mask = np.minimum((conf * 10).astype(int), 9) == i
            ece += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
        r["calibration"] = dict(
            nll=nll(d, y),
            brier=float(((d - np.eye(3)[y]) ** 2).sum(1).mean()),
            ece=float(ece),
        )
    if not set(G) <= set(u):
        return r
    e = labels.isin(GRADE).to_numpy()
    if not e.any():
        return r
    grade = u[G].to_numpy().argmax(1)
    ref = labels[e].map(GRADE).to_numpy()
    s = scores(ref, grade[e], [0, 1, 2])
    q = cohen_kappa_score(ref, grade[e], labels=[0, 1, 2], weights="quadratic")
    s["pd_recall"] = float(s["recall"][2]) if (ref == 2).any() else None
    s.update(
        qwk=float(q) if np.isfinite(q) else None, mae=float(abs(ref - grade[e]).mean())
    )
    r["conditional_grade"] = s
    if name == "ORCHID":
        ok = (pred[e] == 2) & (grade[e] == ref)
        r["diagnosis_and_grade"] = dict(
            n=len(ref), correct=int(ok.sum()), accuracy=float(ok.mean())
        )
        r["joint"] = scores(
            labels.map(dict(Normal=0, OSMF=1, WD=2, MD=3, PD=4)),
            np.where(pred == 2, 2 + grade, pred),
            list(range(5)),
        )
    return r


def paired(models, reference):
    """DataFrames: one ORCHID diagnostic prediction per held-out patient."""
    vals = {}
    for name, u in models.items():
        v = reference.merge(
            u, on=["patient", "label"], suffixes=("_r", "_m"), validate="one_to_one"
        )
        if len(v) != len(u) or len(v) != len(reference):
            raise ValueError("Unmatched patients")
        y = v.label.map(DIAG)
        a = v[[c + "_r" for c in D]].to_numpy().argmax(1) == y
        b = v[[c + "_m" for c in D]].to_numpy().argmax(1) == y
        x = int((a & ~b).sum())
        z = int((b & ~a).sum())
        vals[name] = {
            "reference_only": x,
            "other_only": z,
            "p": float(binomtest(x, x + z, 0.5).pvalue) if x + z else 1.0,
        }
    largest = 0.0
    for i, name in enumerate(sorted(vals, key=lambda k: vals[k]["p"])):
        largest = max(largest, min(1.0, (len(vals) - i) * vals[name]["p"]))
        vals[name]["holm"] = largest
    return vals
