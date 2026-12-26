"""Render trained 2DGS to the shared FA local NPZ contract."""


def run(c, output):
    import sys, argparse, torch, numpy as np
    from pathlib import Path

    sys.path.insert(0, str(Path(c["sugar"]) / "gaussian_splatting_2d"))
    from arguments import ModelParams, PipelineParams
    from scene import Scene
    from gaussian_renderer import GaussianModel, render
    from ogcad.fa_local import export_render
    from utils.mesh_utils import to_cam_open3d
    from PIL import Image
    import json

    model_root = Path(c["model"])
    if not (
        model_root / f"point_cloud/iteration_{c['iterations']}/point_cloud.ply"
    ).is_file():
        raise FileNotFoundError("Missing requested checkpoint")
    metadata = json.loads((model_root / "cameras.json").read_text(encoding="utf8"))
    parser = argparse.ArgumentParser()
    mp = ModelParams(parser)
    pp = PipelineParams(parser)
    a = parser.parse_args(
        [
            "-s",
            c["scene"],
            "-m",
            c["model"],
            "--initialization_prior",
            "",
            "--resolution",
            str(c.get("resolution", 1)),
        ]
    )
    model = GaussianModel(a.sh_degree)
    scene = Scene(mp.extract(a), model, load_iteration=c["iterations"], shuffle=False)
    pipe = pp.extract(a)
    pipe.depth_ratio = 1.0
    model.active_sh_degree = 0
    cameras = scene.getTrainCameras()
    if len(cameras) != c.get("views", len(cameras)) or len(
        {x.image_name for x in cameras}
    ) != len(cameras):
        raise ValueError("Unexpected or duplicate cameras")
    previous = {str(x["img_name"]): x for x in metadata}
    if len(previous) != len(metadata) or set(previous) != {
        str(cam.image_name) for cam in cameras
    }:
        raise ValueError("Checkpoint camera IDs do not match the scene")
    for cam in cameras:
        prev = previous[str(cam.image_name)]
        if not np.allclose(
            cam.camera_center.detach().cpu().numpy(), prev["position"], atol=1e-4
        ) or not np.allclose(cam.R, prev["rotation"], atol=1e-4):
            raise ValueError("Checkpoint and scene have different poses")
    with torch.no_grad():
        for i, (cam, params) in enumerate(zip(cameras, to_cam_open3d(cameras))):
            r = render(cam, model, pipe, torch.zeros(3, device="cuda"))
            z = r["surf_depth"].detach().cpu().numpy()[0].copy()
            valid = np.isfinite(z) & (z > 0) & (z < c["fusion"]["depth_trunc"])
            if cam.gt_alpha_mask is not None:
                valid &= cam.gt_alpha_mask.cpu().numpy().reshape(z.shape) >= 0.5
            if c.get("mask_dir"):
                mask = Image.open(Path(c["mask_dir"]) / (cam.image_name + ".png"))
                mask = (
                    mask.getchannel("A")
                    if "A" in mask.getbands()
                    else mask.convert("L")
                )
                if mask.size != z.shape[::-1]:
                    if not c.get("resize_masks"):
                        raise ValueError("Mask size differs from render")
                    mask = mask.resize(z.shape[::-1], Image.NEAREST)
                valid &= np.asarray(mask) >= 128
            z[~valid] = 0
            path = Path(output) / f"{i:05d}.npz"
            export_render(
                path,
                depth_z=z,
                K=params.intrinsic.intrinsic_matrix,
                w2c=params.extrinsic,
                view_id=cam.image_name,
                normals=r["rend_normal"],
                normal_space="world",
                opacity=r["rend_alpha"].nan_to_num().clamp(0, 1),
            )
            rgb = r["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            np.save(path.with_suffix(".npy"), (rgb * 255).astype(np.uint8))
