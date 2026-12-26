"""One bounded Open3D TSDF, then optional local correction."""

from pathlib import Path
import json, shutil, hashlib
import numpy as np
from . import fa_local as fa


def baseline(frames, out, cfg):
    import open3d as o

    h = cfg["voxel_size"]
    trunc = cfg.get("truncation", 5 * h)
    far = cfg.get("depth_trunc", 3.0)
    if not 0 < h <= trunc or not np.isfinite([h, trunc, far]).all() or far <= 0:
        raise ValueError("Invalid fusion scale")
    api = o.pipelines.integration
    volume = api.ScalableTSDFVolume(h, trunc, api.TSDFVolumeColorType.RGB8)
    ids = set()
    paths = sorted(Path(frames).glob("*.npz"))
    if len(paths) < 2 or len(paths) != cfg.get("views", len(paths)):
        raise ValueError("Unexpected view count")
    for i, path in enumerate(paths):
        f = fa.Frame.load(path, i)
        if f.view_id in ids or not f.view_id:
            raise ValueError("Duplicate or empty view ID")
        ids.add(f.view_id)
        height, width = f.depth.shape
        K = f.K
        intr = o.camera.PinholeCameraIntrinsic(
            width, height, K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        )
        rgb_path = path.with_suffix(".npy")
        rgb = (
            np.load(rgb_path)
            if rgb_path.exists()
            else np.full((height, width, 3), 160, np.uint8)
        )
        if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected aligned RGB8")
        if (f.depth >= far).any():
            raise ValueError("Gate far depths before fusion for matching FA inputs")
        img = o.geometry.Image
        data = o.geometry.RGBDImage.create_from_color_and_depth(
            img(np.ascontiguousarray(rgb)),
            img(f.depth.astype(np.float32)),
            depth_scale=1.0,
            depth_trunc=far,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(data, intr, np.linalg.inv(f.c2w))
    mesh = volume.extract_triangle_mesh()
    labels, counts, _ = mesh.cluster_connected_triangles()
    if not len(counts) or max(counts) < 50:
        raise ValueError("No valid TSDF component")
    mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(labels)] < max(counts))
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    fa.write_mesh(
        out / "baseline.ply",
        np.asarray(mesh.vertices),
        np.asarray(mesh.triangles),
        ("vertex", np.rint(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)),
    )


def evidence(frames, h, cfg, dest):
    options = dict(
        max_vcm_points=cfg.get("max_vcm_points", 12000),
        vcm_samples=cfg.get("vcm_samples", 4096),
    )
    signature = hashlib.sha256(
        json.dumps([fa.VERSION, h, options], sort_keys=True).encode()
    )
    for path in sorted(Path(frames).glob("*.npz")):
        signature.update(hashlib.sha256(path.read_bytes()).digest())
    key = signature.hexdigest()
    folder = Path(cfg["cache_dir"]) / key if cfg.get("cache_dir") else dest
    manifest = folder / "signature.json"
    target = folder / "features.npz"
    if manifest.exists():
        if json.loads(manifest.read_text()) != [
            key,
            hashlib.sha256(target.read_bytes()).hexdigest(),
        ]:
            raise ValueError("Invalid feature cache")
        return target
    result = fa.extract_features(frames, h, folder, **options)
    manifest.write_text(
        json.dumps([key, hashlib.sha256(target.read_bytes()).hexdigest()])
    )
    return result


def local(mesh, frames, out, cfg):
    h = cfg["voxel_size"]
    features = None
    if cfg.get("vcm", True):
        features = evidence(frames, h, cfg, out / "features")
    candidate = out / "local/hybrid_local.ply"
    try:
        report = fa.run(
            mesh,
            frames,
            features,
            h,
            out / "local",
            cfg.get("proposal", "fused"),
            cfg.get("localizer", "coarse_fine"),
            cfg.get("max_candidates", 2048),
        )
        v, f, c = fa.read_mesh(mesh)
        w, g, d = fa.read_mesh(candidate)
        if (
            not np.array_equal(f, g)
            or v.shape != w.shape
            or not np.isfinite(w).all()
            or np.linalg.norm(v - w, axis=1).max() > 0.501 * h
            or (c is not None and (d is None or not np.array_equal(c[1], d[1])))
        ):
            raise RuntimeError("Geometry or color validation failed")
        reason = (
            None if report["correction"].get("moved_vertices") else "No accepted motion"
        )
    except RuntimeError as error:
        if not str(error).startswith(
            ("Geometry or color", "Output colors", "Export changed")
        ):
            raise
        reason = str(error)
    shutil.copyfile(mesh if reason else candidate, out / "selected.ply")
    import trimesh

    m = trimesh.load(str(out / "selected.ply"), process=False)
    counts = np.bincount(m.edges_unique_inverse)
    quality = dict(
        vertices=len(m.vertices),
        faces=len(m.faces),
        boundary_edges=int((counts == 1).sum()),
        nonmanifold_edges=int((counts > 2).sum()),
        components=int(m.body_count),
        watertight=bool(m.is_watertight),
    )
    (out / "quality.json").write_text(json.dumps(quality, indent=2))
    (out / "selection.json").write_text(
        json.dumps({"fallback": reason, "source": str(mesh)}, indent=2)
    )


def demo(out):
    from .rounded import generate

    frames, _ = generate(out / "fixture")
    cfg = dict(
        voxel_size=0.025,
        depth_trunc=5.0,
        max_candidates=64,
        max_vcm_points=240,
        vcm_samples=256,
    )
    baseline(frames, out, cfg)
    local(out / "baseline.ply", frames, out, cfg)
