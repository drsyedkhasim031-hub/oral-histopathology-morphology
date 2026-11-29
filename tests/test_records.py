import json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from PIL import Image
from tests.synthetic import generate
from oral import collect, prepare
from oral.data import splits, read_manifest
from oral.metrics import D


class RecordTest(unittest.TestCase):
    def test_native_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            t = Path(temp)
            Image.new("RGB", (640, 512), "purple").save(t / "field.png")
            rows = [
                dict(
                    cohort="Rahman",
                    patient="fake",
                    image="one",
                    patch="p",
                    label="Normal",
                    path="field.png",
                    policy="tile",
                    stride="256",
                ),
                dict(
                    cohort="Rahman",
                    patient="fake2",
                    image="two",
                    patch="p",
                    label="OSCC",
                    path="field.png",
                    policy="resize",
                    stride="",
                ),
            ]
            pd.DataFrame(rows).to_csv(t / "units.csv", index=False)
            with patch.object(
                sys,
                "argv",
                [
                    "prepare",
                    "images",
                    "--manifest",
                    str(t / "units.csv"),
                    "--out",
                    str(t / "patches"),
                ],
            ):
                prepare.main()
            f = read_manifest(t / "patches/manifest.csv")
            self.assertEqual(len(f), 3)
            self.assertEqual(f.left.tolist(), ["0", "128", "0"])

    def test_pool_complete_study(self):
        with tempfile.TemporaryDirectory() as temp:
            t = Path(temp)
            generate(t / "raw")
            manifest = t / "raw/manifest.csv"
            f = read_manifest(manifest)
            paths = []
            for i, (_, _, fold) in enumerate(splits(f[f.cohort == "ORCHID"], 42)):
                path = t / str(i)
                path.mkdir()
                paths.append(str(path))
                fold.to_csv(path / "manifest_ORCHID.csv", index=False)
                u = fold[["patient", "label", "cohort"]].drop_duplicates().copy()
                u[D] = [0.25, 0.35, 0.40]
                u.to_csv(path / "units_ORCHID.csv", index=False)
            with patch.object(
                sys,
                "argv",
                [
                    "collect",
                    "--manifest",
                    str(manifest),
                    "--out",
                    str(t / "result"),
                    *paths,
                ],
            ):
                collect.main()
            self.assertEqual(
                json.loads((t / "result/metrics.json").read_text())["diagnosis"]["n"],
                50,
            )
