import json, tempfile, unittest
from pathlib import Path
import numpy as np
from ogcad.pipeline import load, ROOT, stages, mesh
from ogcad.evaluate import similarity, inputs
from ogcad.scene import build_scene
from ogcad.fa_local import read_mesh
from ogcad.fusion import demo
from ogcad.export import export
from ogcad.curves import process


class Native(unittest.TestCase):
    def test_modes(self):
        c = load(ROOT / "configs/pipeline.json")
        for mode, seq in [
            ("baseline", []),
            ("local", ["local"]),
            ("joint", ["local", "refine"]),
            ("baseline_joint", ["refine"]),
        ]:
            c.update(source="checkpoint", mode=mode)
            self.assertEqual(stages(c), ["render", "fuse"] + seq + ["export"])
            self.assertEqual(
                mesh(c, False).name,
                "selected.ply" if "local" in seq else "baseline.ply",
            )

    def test_alignment(self):
        x = np.eye(3)
        y = 2 * x[:, [2, 0, 1]] + [5, 4, 3]
        A, t = similarity(x, y)
        np.testing.assert_allclose(x @ A + t, y)
        with self.assertRaises(ValueError):
            similarity(x * 0, y)

    def test_missing_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                inputs(dict(scan=24, dtu=tmp, gt=tmp))

    def test_resize(self):
        with tempfile.TemporaryDirectory() as tmp:
            z = np.ones((1, 4, 6))
            K = np.array([[[4.0, 0, 2.5], [0, 4, 1.5], [0, 0, 1]]])
            build_scene(
                np.ones((1, 4, 6, 3)),
                z,
                6 * z,
                [np.eye(4)],
                K,
                tmp,
                training_size=(12, 8),
            )
            p = Path(tmp)
            self.assertIn(
                "12 8 8.0 8.0 5.5 3.5", (p / "sparse/0/cameras.txt").read_text()
            )
            n = np.load(p / "estimated_dense_normal/00001.npy")
            np.testing.assert_allclose(np.linalg.norm(n, axis=2), 1)

    def test_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            demo(p)
            self.assertEqual(
                (p / "baseline.ply").read_bytes(), (p / "selected.ply").read_bytes()
            )
            self.assertTrue(json.loads((p / "selection.json").read_text())["fallback"])
            curves = process(p / "selected.ply", p / "curves")
            np.testing.assert_array_equal(
                read_mesh(curves)[1], read_mesh(p / "baseline.ply")[1]
            )
            export(curves, p / "export", 1.0)
            self.assertTrue((p / "export/mesh.3mf").is_file())
