import unittest
import numpy as np
import pandas as pd
from oral.data import splits, validate, patient_batches
from oral.morph import targets, retained
from oral.metrics import aggregate, fit_temperature, calibrated, report


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            [
                dict(
                    cohort="ORCHID",
                    patient=f"{k}-{i}",
                    image="a",
                    patch="0",
                    label=k,
                    path=f"{k}-{i}.png",
                    lesion="",
                    mag="",
                    region="",
                )
                for k in ("Normal", "OSMF", "WD", "MD", "PD")
                for i in range(30)
            ]
        )

    def test_grouped(self):
        f = validate(self.frame)
        seen = set()
        for fit, cal, test in splits(f, 8):
            ids = [set(x.patient) for x in (fit, cal, test)]
            self.assertEqual([len(x) for x in ids], [105, 15, 30])
            self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
            self.assertFalse(seen & ids[2])
            seen |= ids[2]
        self.assertEqual(len(seen), 150)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            validate(pd.concat([self.frame, self.frame.iloc[:1]]))

    def test_hierarchy(self):
        f = self.frame.iloc[[0, 0, 0]].copy()
        f["image"] = ["a", "a", "b"]
        f["patch"] = ["0", "1", "2"]
        a = aggregate(
            f, np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]]), np.ones((3, 3)) / 3
        )
        np.testing.assert_allclose(a[["d0", "d1", "d2"]].to_numpy(), [[0.5, 0.5, 0]])
        self.assertEqual(len(list(patient_batches(f, 4, 3, 8))), 3)

    def test_pixel_targets(self):
        m = np.zeros((512, 512), int)
        m[:4, :4] = 1
        m[240:245, 210:215] = 2
        m = retained(m, np.array([0, 0.81, 0.80]))
        t = targets(m, 8)
        self.assertEqual(t["n"], 1)
        self.assertAlmostEqual(float(t["density"].sum()), 1.0, places=5)
        self.assertEqual(t["fg"][0, 0], 1.0)
        self.assertEqual(targets(np.zeros_like(m), 8)["n"], 0)
        self.assertTrue(np.isfinite(t["desc"]).all())

    def test_metrics(self):
        f = self.frame[self.frame.label.isin(["WD", "MD", "PD"])].copy()
        g = np.eye(3)[f.label.map(dict(WD=0, MD=1, PD=2))]
        d = np.tile([0.05, 0.05, 0.90], (len(g), 1))
        d[0] = [0.8, 0.1, 0.1]
        units = aggregate(f, d, g)
        out = report(units, "ORCHID")
        self.assertEqual(out["conditional_grade"]["correct"], 90)
        self.assertEqual(out["diagnosis_and_grade"]["correct"], 89)
        a = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
        t = fit_temperature(a, [0, 1])
        self.assertTrue(0.25 <= t <= 3)
        np.testing.assert_array_equal(calibrated(a, t).argmax(1), [0, 1])
