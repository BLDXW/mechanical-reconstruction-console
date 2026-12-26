"""Analytic rounded box; genuine depth+normal views, no sharp CAD edge."""

import argparse, json
from pathlib import Path
import numpy as np
from skimage.measure import marching_cubes


def look_at(eye):
    z = -eye / np.linalg.norm(eye)
    up = np.array([0.0, 0.0, 1.0])
    if abs(z @ up) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    out = np.eye(4)
    out[:3, :3] = np.stack([x, y, z], axis=1)
    out[:3, 3] = eye
    return out


from .fa_local import write_mesh, run


def sdf(p, inner, r):
    q = np.abs(p) - inner
    return (
        np.linalg.norm(np.maximum(q, 0), axis=-1)
        + np.minimum(np.max(q, axis=-1), 0)
        - r
    )


def generate(out, h=0.025):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    frames = out / "frames"
    frames.mkdir()
    inner = np.array([0.27, 0.20, 0.10])
    r = 3 * h
    n = 144
    K = np.array([[n * 1.5, 0, (n - 1) / 2], [0, n * 1.5, (n - 1) / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(n), np.arange(n))
    d = np.stack(
        [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1
    )
    length = np.linalg.norm(d, axis=-1)
    d = d / length[..., None]
    eyes = []
    for elev in [-0.5, 0.5]:
        for t in np.arange(6) * np.pi / 3:
            eyes.append(np.array([1.12 * np.cos(t), 1.12 * np.sin(t), elev]))
    for i, cam in enumerate(eyes):
        c2w = look_at(cam)
        D = d @ c2w[:3, :3].T
        t = np.zeros((n, n))
        hit = np.zeros((n, n), bool)
        for k in range(90):
            p = cam + t[..., None] * D
            q = sdf(p, inner, r)
            active = (t < 3) & ~hit
            hit |= active & (np.abs(q) < 1e-5)
            t[active & ~hit] += np.maximum(q[active & ~hit], 1e-5)
            if not (active & ~hit).any():
                break
        p = cam + t[..., None] * D
        normal = np.maximum(np.abs(p) - inner, 0) * np.sign(p)
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
        normal[~hit] = 0
        np.savez_compressed(
            frames / f"{i:03d}.npz",
            depth=np.where(hit, t / length, 0),
            normals=normal,
            K=K,
            c2w=c2w,
            view_id=f"rounded_{i}",
        )
    origin = np.array([-0.45, -0.4, -0.3])
    end = -origin
    grid = np.stack(
        np.meshgrid(
            *[np.arange(a, b + h * 0.5, h) for a, b in zip(origin, end)], indexing="ij"
        ),
        -1,
    )
    field = sdf(grid, inner, r)
    V, F, _, _ = marching_cubes(field, level=0.0, spacing=(h, h, h))
    V += origin
    write_mesh(out / "baseline.ply", V, F.astype(int), None)
    return frames, out / "baseline.ply"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="rounded_control")
    a = p.parse_args()
    out = Path(a.out)
    frames, mesh = generate(out)
    r = run(mesh, frames, None, 0.025, out / "refined", budget=512)
    print(
        "ROUNDED_CONTROL",
        json.dumps(
            {
                "accepted_anchors": r["support"]["accepted_anchors"],
                "moved_vertices": r["correction"]["moved_vertices"],
                "known_sharp_edges": 0,
                "note": "analytic rounded box baseline, not TSDF",
            }
        ),
        flush=True,
    )
