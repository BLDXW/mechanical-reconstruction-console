"""Freeze one camera-only similarity for every output of a scene."""

from pathlib import Path
import json, subprocess, sys
import numpy as np


def similarity(src, dst):
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if (
        src.shape != dst.shape
        or src.ndim != 2
        or src.shape[1] != 3
        or not np.isfinite([src, dst]).all()
    ):
        raise ValueError("Invalid camera centers")
    x, y = src - src.mean(0), dst - dst.mean(0)
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
        raise ValueError("Degenerate camera layout")
    u, s, v = np.linalg.svd(x.T @ y)
    sign = np.ones(3)
    sign[-1] = np.sign(np.linalg.det(u @ v))
    A = (u * sign) @ v * (s @ sign / (x * x).sum())
    return A, dst.mean(0) - src.mean(0) @ A


def inputs(c):
    scan = int(c["scan"])
    scene = Path(c["dtu"]) / f"scan{scan}"
    gt = Path(c["gt"])
    for path in [
        gt / f"ObsMask/Plane{scan}.mat",
        gt / f"ObsMask/ObsMask{scan}_10.mat",
        gt / f"Points/stl/stl{scan:03}_total.ply",
        scene / "cameras.npz",
    ]:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    names = sorted(p.stem for p in (scene / "images").glob("*.png"))
    if len(names) != c["views"] or len(list((scene / "mask").glob("*.png"))) != len(
        names
    ):
        raise ValueError("Incomplete DTU views")
    from PIL import Image

    for path in (scene / "mask").glob("*.png"):
        with Image.open(path) as mask:
            if mask.size != (1600, 1200):
                raise ValueError("Upstream DTU culling requires 1600x1200 masks")
    return names, scene


def evaluate(c, out):
    import trimesh
    from .pipeline import mesh, stages

    names, scene = inputs(c)
    root = Path(c["run"])
    cameras = {}
    for path in sorted((root / "render").glob("*.npz")):
        with np.load(path) as z:
            name = str(z["view_id"].item())
            name = c.get("view_map", {}).get(name, name)
            if name in cameras:
                raise ValueError("Duplicate mapped ID")
            cameras[name] = z["c2w"][:3, 3]
    if set(names) != set(cameras):
        raise ValueError("Provide explicit view_map for DTU")
    dst = []
    with np.load(scene / "cameras.npz") as data:
        S = data["scale_mat_0"]
        if S[0, 0] <= 0 or not np.allclose(S[:3, :3], np.eye(3) * S[0, 0]):
            raise ValueError("DTU requires shared isotropic scale")
        for i in range(len(names)):
            if not np.allclose(S, data[f"scale_mat_{i}"]):
                raise ValueError("Different scales")
            P = data[f"world_mat_{i}"] @ S
            dst.append(np.linalg.solve(P[:3, :3], -P[:3, 3]))
    src = np.array([cameras[n] for n in names])
    A, t = similarity(src, dst)
    err = np.linalg.norm(src @ A + t - dst, axis=1)
    if err.max() > c.get("max_camera_error", 0.05):
        raise ValueError("Camera alignment residual exceeds limit")
    alignment = dict(
        matrix=A.tolist(), translation=t.tolist(), ids=names, max_error=float(err.max())
    )
    frozen = Path(c.get("alignment", root / "alignment.json"))
    if frozen.exists():
        if json.loads(frozen.read_text()) != alignment:
            raise ValueError("Frozen alignment mismatch")
    else:
        with frozen.open("x") as f:
            json.dump(alignment, f, indent=2)
    folder = Path(c["sugar"]) / "gaussian_splatting_2d/scripts/eval_dtu"
    sys.path.insert(0, str(folder))
    from evaluate_single_scene import cull_scan

    code = (folder / "eval.py").read_text(encoding="utf8")
    if code.count("np.random.default_rng()") != 1:
        raise ValueError("Check upstream sampler version")
    script = out / "eval_seeded.py"
    script.write_text(
        code.replace(
            "np.random.default_rng()", f"np.random.default_rng({int(c.get('seed',55))})"
        ),
        encoding="utf8",
    )
    jobs = {"baseline": root / "fuse/baseline.ply"}
    if "local" in stages(c):
        jobs["local"] = root / "local/selected.ply"
    if "curves" in stages(c):
        jobs["curves"] = root / "curves/curves.ply"
    if "refine" in stages(c):
        jobs[c["mode"]] = mesh(c)
    results = {}
    for label, path in jobs.items():
        dest = out / label
        dest.mkdir()
        m = trimesh.load(str(path), force="mesh", process=False)
        m.vertices = m.vertices @ A + t
        m.export(str(dest / "aligned.ply"))
        culled = str(dest / "culled_mesh.ply")
        cull_scan(
            str(c["scan"]), str(dest / "aligned.ply"), culled, instance_dir=str(scene)
        )
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--data",
                culled,
                "--scan",
                str(c["scan"]),
                "--mode",
                "mesh",
                "--dataset_dir",
                c["gt"],
                "--vis_out_dir",
                str(dest),
            ],
            check=True,
        )
        results[label] = json.loads((dest / "results.json").read_text())
        if not all(
            np.isfinite(results[label][k]) for k in ("mean_d2s", "mean_s2d", "overall")
        ):
            raise ValueError("Invalid DTU metrics")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
