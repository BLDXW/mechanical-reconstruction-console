import argparse, pathlib, sys, importlib.util, inspect, json, time
import numpy as np, torch
from PIL import Image

q = argparse.ArgumentParser()
q.add_argument("--scene", type=pathlib.Path, required=True)
q.add_argument("--root", type=pathlib.Path, required=True)
q.add_argument("--sugar", type=pathlib.Path, required=True)
a = q.parse_args()
ROOT = a.root
s = a.scene
if (s / "estimated_dense_depth").exists() or (s / "estimated_dense_normal").exists():
    q.error("priors already exist; do not overwrite")
sys.path.insert(0, str(a.sugar / "gaussian_splatting_2d"))
from scene.colmap_loader import read_intrinsics_text, read_extrinsics_text

cams = read_intrinsics_text(s / "sparse/0/cameras.txt")
ims = read_extrinsics_text(s / "sparse/0/images.txt")
sys.path.insert(0, str(ROOT / "Metric3D"))
sys.path.insert(0, str(ROOT / "metric-packages"))
from mmengine import Config
from mono.model.monodepth_model import get_configured_monodepth_model

spec = importlib.util.spec_from_file_location(
    "metric_author", a.sugar / "estimate_depth_normal_priors.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
code = inspect.getsource(mod.run_metric3d).replace(
    "2892.33 * scale, 2883.18 * scale, 777 * scale, 581 * scale",
    "K[0,0] * scale, K[1,1] * scale, K[0,2] * scale, K[1,2] * scale",
)
exec(code, mod.__dict__)
m = get_configured_monodepth_model(
    Config.fromfile(
        str(ROOT / "Metric3D/mono/configs/HourglassDecoder/vit.raft5.giant2.py")
    )
)
w = torch.load(
    ROOT / "Metric3D-weights/metric_depth_vit_giant2_800k.pth", map_location="cpu"
)
m.load_state_dict(w["model_state_dict"], strict=False)
del w
m = m.cuda().eval()
for folder in ["estimated_dense_depth", "estimated_dense_normal"]:
    (s / folder).mkdir()
t = time.time()
for im in ims.values():
    c = cams[im.camera_id]
    if c.model != "PINHOLE":
        raise ValueError("use COLMAP undistorted PINHOLE scene")
    fx, fy, cx, cy = c.params
    mod.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    rgb = np.asarray(Image.open(s / "images" / im.name).convert("RGB"))
    d, n = mod.run_metric3d(rgb, m)
    d = d.cpu().numpy()
    n = n.cpu().numpy()
    valid = np.isfinite(d) & (d > 0) & np.isfinite(n).all(-1)
    name = pathlib.Path(im.name).stem
    np.save(s / "estimated_dense_depth" / (name + ".npy"), np.where(valid, d, 0))
    np.save(
        s / "estimated_dense_normal" / (name + ".npy"),
        np.where(
            valid[..., None],
            n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8),
            0,
        ),
    )
    print("prior ready", name, flush=True)
(s / "metric3d_prior_manifest.json").write_text(
    json.dumps(
        {
            "model": "metric3d_vit_giant2",
            "views": len(ims),
            "seconds": time.time() - t,
            "intrinsics": "per-view undistorted COLMAP K",
        },
        indent=2,
    )
)
