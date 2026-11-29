import unittest, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch
from oral.engine import train, save, restore, predict
from oral.model import build, NAMES
from oral.objective import objective

torch.set_num_threads(2)


class NetworkTest(unittest.TestCase):
    def test_all_open_models(self):
        for name in NAMES:
            if name == "conch":
                continue
            with self.subTest(name=name), torch.inference_mode():
                m = build(name, False).eval()
                o = m(torch.zeros(1, 3, 128, 128))
                self.assertEqual(tuple(o["diag"].shape), (1, 3))
                if name == "proposed":
                    self.assertIsNone(o["maps"])
                    self.assertTrue((o["q"][:, 0] >= o["q"][:, 1]).all())
                    torch.testing.assert_close(o["grade"].sum(1), torch.ones(1))
                del m, o

    def test_objective_empty_and_eligible(self):
        m = build("proposed", False)
        out = m(torch.randn(4, 3, 128, 128), aux=True)
        fg = torch.zeros(2, 32, 32)
        fg[1, 0, 0] = 1
        t = dict(
            n=torch.tensor([0, 9]),
            fg=fg,
            valid=torch.ones_like(fg, dtype=torch.bool),
            density=fg,
            dist=fg,
            desc=torch.zeros(2, 2, 8),
        )
        loss = objective(out, torch.tensor([0, 2]), torch.tensor([-1, 2]), t, "full")
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for module in [
            m.diag,
            m.grade,
            m.maps,
            m.anchor[0],
            m.anchor[1],
            m.families[0].gate,
        ]:
            self.assertTrue(all(p.grad is not None for p in module.parameters()))

    def test_real_geometry_training_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rgb = np.random.default_rng(4).integers(
                0, 255, (512, 512, 3), dtype=np.uint8
            )
            Image.fromarray(rgb).save(base / "x.png")
            ids = np.zeros((512, 512), int)
            for j in range(9):
                ids[10 + j * 12 : 15 + j * 12, 20:27] = j + 1
            np.savez(base / "x.npz", ids=ids, scores=np.ones(10))
            data = pd.DataFrame(
                [
                    dict(
                        cohort="ORCHID",
                        patient="fake",
                        image="a",
                        patch="b",
                        lesion="",
                        label="WD",
                        path=str(base / "x.png"),
                        mask=str(base / "x.npz"),
                    )
                ]
            )
            cfg = dict(
                seed=3,
                model="proposed",
                queries=2,
                depth=1,
                ab="full",
                lr=0.0003,
                steps=1,
                batch=1,
                accumulate=1,
                epochs=1,
                grid=8,
            )
            cpu = torch.device("cpu")
            m, s = train(data, cfg, cpu, False)
            d, g = predict(m, data, s, cpu, 1)
            save(base / "m.pt", m, cfg, s, 1.0)
            del m
            m, r = restore(base / "m.pt", cpu)
            d2, g2 = predict(m, data, r["stats"], cpu, 1)
            np.testing.assert_allclose(d, d2)
            np.testing.assert_allclose(g, g2)
