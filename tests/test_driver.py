import contextlib, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np, pandas as pd, torch
from oral import run, uncertainty, compare, infer, prepare
from oral.model import build, ABLATIONS
from oral.engine import degrade
from oral.data import inner_splits, read_manifest
from tests.synthetic import generate


def invoke(fn, *args):
    with (
        patch.object(sys, "argv", ["oral", *map(str, args)]),
        contextlib.redirect_stdout(io.StringIO()) as out,
    ):
        fn()
    return out.getvalue()


class DriverTest(unittest.TestCase):
    def test_ablations(self):
        torch.set_num_threads(2)
        with torch.no_grad():
            for ab in ABLATIONS:
                m = build("proposed", False, n=2, depth=1, ab=ab).eval()
                o = m(torch.rand(1, 3, 96, 96), aux=True)
                self.assertEqual(o["maps"] is None, ab in ("no_teacher", "no_fpn_loss"))
                torch.testing.assert_close(o["grade"].sum(1), torch.ones(1))
                del m, o

    def test_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "raw"
            generate(data)
            manifest = data / "manifest.csv"
            f = read_manifest(manifest)
            src = f[f.cohort == "ORCHID"]
            for a, b in inner_splits(src, 7):
                self.assertFalse(set(a.patient) & set(b.patient))
            self.assertEqual(
                len(run.candidates(dict(model="proposed"), True, [20, 40])), 12
            )
            self.assertEqual(len(run.candidates(dict(model="resnet50"), True, [40])), 3)
            args = [
                "--manifest",
                manifest,
                "--model",
                "proposed",
                "--steps",
                1,
                "--epochs",
                1,
                "--batch",
                1,
                "--accumulate",
                1,
                "--offline-random",
                "--device",
                "cpu",
                "--queries",
                2,
                "--depth",
                1,
            ]
            invoke(
                run.main, "validate", "--out", root / "ignored", "--manifest", manifest
            )
            cv = root / "cv"
            invoke(run.main, "cv", "--fold", 1, "--out", cv, *args)
            fold = cv / "fold1"
            r = json.loads((cv / "metrics.json").read_text())
            self.assertEqual(r["diagnosis"]["n"], 10)
            invoke(
                run.main,
                "score",
                "--manifest",
                fold / "manifest_ORCHID.csv",
                "--checkpoint",
                fold / "student.pt",
                "--out",
                root / "score",
                "--condition",
                "jpeg70",
            )
            pred = json.loads(
                invoke(infer.main, fold / "student.pt", data / "img000.png")
            )
            self.assertAlmostEqual(sum(pred["patch_diagnosis"].values()), 1, places=5)
            compare_json = json.loads(
                invoke(compare.main, cv / "oof.csv", "self=" + str(cv / "oof.csv"))
            )
            self.assertEqual(compare_json["self"]["holm"], 1.0)
            u = json.loads(
                invoke(
                    uncertainty.main,
                    cv / "oof.csv",
                    "--endpoint",
                    "diagnosis",
                    "--seed",
                    8,
                    "--reps",
                    4,
                )
            )
            self.assertEqual(u["clusters"], 10)
            ext = root / "external"
            invoke(run.main, "external", "--out", ext, *args)
            self.assertEqual(len(pd.read_csv(ext / "source/units_Multi-OSCC.csv")), 3)
            self.assertEqual(len(pd.read_csv(ext / "source/units_NDB-UFES.csv")), 2)
            empty = f.copy()
            empty["mask"] = ""
            empty.to_csv(root / "empty.csv", index=False)
            src.to_csv(root / "cache.csv", index=False)
            invoke(
                prepare.main,
                "attach-masks",
                "--manifest",
                root / "empty.csv",
                "--cache-manifest",
                root / "cache.csv",
                "--out",
                root / "cached",
            )
            cached = read_manifest(root / "cached/manifest.csv")
            self.assertTrue(cached[cached.cohort == "ORCHID"]["mask"].ne("").all())

    def test_degrade(self):
        for c in ("original", "stain15", "stain30", "blur06", "blur12", "jpeg70"):
            x = np.full((32, 32, 3), 123, dtype="uint8")
            self.assertEqual(degrade(x, c, np.random.default_rng(42)).shape, x.shape)
