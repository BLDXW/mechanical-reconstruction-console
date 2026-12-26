"""Build COLMAP text scene in exactly the VGGT preprocessed image coordinates."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def build_scene(
    images,
    depth,
    confidence,
    extrinsics,
    intrinsics,
    output,
    threshold=5.0,
    stride=8,
    training_size=None,
):
    from PIL import Image

    if len({len(t) for t in (images, depth, confidence, extrinsics, intrinsics)}) != 1:
        raise ValueError("Unequal view counts")
    if Path(output).exists() and any(Path(output).iterdir()):
        raise FileExistsError(output)
    out = Path(output)
    sparse = out / "sparse/0"
    sparse.mkdir(parents=True, exist_ok=True)
    for d in ["images", "estimated_dense_depth", "estimated_dense_normal"]:
        (out / d).mkdir(exist_ok=True)
    cameras = []
    poses = []
    points = []
    pid = 0
    for i, (rgb, z, conf, E, K) in enumerate(
        zip(images, depth, confidence, extrinsics, intrinsics), 1
    ):
        h, w = z.shape
        if (
            rgb.shape != (h, w, 3)
            or conf.shape != (h, w)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
        ):
            raise ValueError("Invalid image grid or intrinsics")
        R = E[:3, :3]
        if (
            not np.isfinite(E).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or np.linalg.det(R) < 0
        ):
            raise ValueError("Invalid camera pose")
        if not np.isfinite(z).all() or not np.isfinite(conf).all():
            raise ValueError("Nonfinite prior")
        if training_size:
            W, H = training_size
            K = K.copy()
            for j, scale in enumerate((W / w, H / h)):
                K[j, j] *= scale
                K[j, 2] = (K[j, 2] + 0.5) * scale - 0.5
            rgb = (
                np.asarray(
                    Image.fromarray(np.uint8(rgb.clip(0, 1) * 255)).resize(
                        (W, H), Image.BILINEAR
                    )
                )
                / 255.0
            )
            z, conf = [
                np.asarray(
                    Image.fromarray(a.astype("float32")).resize((W, H), Image.NEAREST)
                )
                for a in (z, conf)
            ]
            w, h = W, H
        name = f"{i:05d}.png"
        Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).save(out / "images" / name)
        y, x = np.mgrid[:h, :w]
        cam = np.stack(
            ((x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z), -1
        )
        n = np.cross(np.gradient(cam, axis=0), np.gradient(cam, axis=1))
        norm = np.linalg.norm(n, axis=-1, keepdims=True)
        n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 1e-10)
        n[norm[..., 0] <= 1e-10] = [0, 0, -1]
        np.save(out / "estimated_dense_depth" / f"{i:05d}.npy", z)
        np.save(out / "estimated_dense_normal" / f"{i:05d}.npy", n)
        q = Rotation.from_matrix(E[:3, :3]).as_quat()[[3, 0, 1, 2]]
        cameras.append(f"{i} PINHOLE {w} {h} {K[0,0]} {K[1,1]} {K[0,2]} {K[1,2]}")
        tracks = []
        for yy in range(0, h, stride):
            for xx in range(0, w, stride):
                if (
                    not np.isfinite(z[yy, xx])
                    or z[yy, xx] <= 0
                    or conf[yy, xx] < threshold
                ):
                    continue
                pid += 1
                p = (cam[yy, xx] - E[:3, 3]) @ E[:3, :3]
                color = np.uint8(np.clip(rgb[yy, xx], 0, 1) * 255)
                idx = len(tracks)
                tracks.append(f"{xx} {yy} {pid}")
                points.append(" ".join(map(str, [pid, *p, *color, 0, i, idx])))
        poses.extend(
            [" ".join(map(str, [i, *q, *E[:3, 3], i, name])), " ".join(tracks)]
        )
    if not points:
        raise ValueError("No confident points for Gaussian initialization")
    for name, rows in [("cameras", cameras), ("images", poses), ("points3D", points)]:
        (sparse / f"{name}.txt").write_text("\n".join(rows) + "\n")
