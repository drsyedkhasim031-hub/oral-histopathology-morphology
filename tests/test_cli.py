import itertools, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from oral.data import FINE, validate
from oral.metrics import paired
from oral.color import lab, fromlab


class FlowTest(unittest.TestCase):
    def test_reinhard_roundtrip(self):
        rng = np.random.default_rng(4)
        x = rng.integers(0, 256, (40, 40, 3), dtype="uint8")
        self.assertLessEqual(np.max(abs(fromlab(lab(x)).astype(int) - x)), 1)

    def test_external_schema(self):
        f = pd.DataFrame(
            [
                dict(
                    cohort="Multi-OSCC",
                    patient="one",
                    image=m + r,
                    patch="0",
                    label="PD",
                    path=m + r + ".png",
                    mag=m,
                    region=r,
                )
                for m, r in itertools.product(("200", "400", "1000"), ("core", "edge"))
            ]
        )
        validate(f)
        with self.assertRaises(ValueError):
            validate(f.iloc[:-1])

    def test_paired(self):
        a = pd.DataFrame(
            dict(
                patient=["a", "b", "c"],
                label=["Normal"] * 3,
                d0=[1.0, 1.0, 1.0],
                d1=0.0,
                d2=0.0,
            )
        )
        b = a.copy()
        b.loc[0, ["d0", "d1"]] = [0.0, 1.0]
        self.assertEqual(paired({"test": b}, a)["test"]["reference_only"], 1)

    def test_prepare_and_group(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            Image.new("RGB", (512, 512), "pink").save(path / "slide.png")
            src = pd.DataFrame(
                [
                    dict(
                        cohort="ORCHID",
                        patient=f"{cl}{i}",
                        image="im",
                        patch="0",
                        path="slide.png",
                        label=cl,
                        policy="supplied",
                    )
                    for cl in FINE
                    for i in range(10)
                ]
            )
            src.to_csv(path / "source.csv", index=False)

            def call(module, args):
                subprocess.run(
                    [sys.executable, "-m", module, *map(str, args)],
                    check=True,
                    capture_output=True,
                )

            call(
                "oral.prepare",
                [
                    "images",
                    "--manifest",
                    path / "source.csv",
                    "--out",
                    path / "patches",
                ],
            )
            call(
                "oral.run",
                [
                    "split",
                    "--manifest",
                    path / "patches/manifest.csv",
                    "--out",
                    path / "splits",
                ],
            )
            self.assertEqual(len(pd.read_csv(path / "splits/fold1/test.csv")), 10)
