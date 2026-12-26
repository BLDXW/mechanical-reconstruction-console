import argparse, pathlib, shutil, time, json
import pycolmap as p

q = argparse.ArgumentParser()
q.add_argument("--images", type=pathlib.Path, required=True)
q.add_argument("--output", type=pathlib.Path, required=True)
a = q.parse_args()
if a.output.exists():
    q.error("output already exists; use new run name")
if len(list(a.images.glob("*"))) < 3:
    q.error("need at least 3 overlapping photos; more recommended")
work = a.output.parent / (a.output.name + "_sfm")
work.mkdir(parents=True, exist_ok=False)
t = time.time()
p.extract_features(
    work / "database.db",
    a.images,
    camera_mode=p.CameraMode.SINGLE,
    reader_options={"camera_model": "SIMPLE_RADIAL"},
    extraction_options={"num_threads": 4, "max_image_size": 1600},
    device=p.Device.cpu,
)
p.match_exhaustive(
    work / "database.db",
    matching_options={"num_threads": 4, "sift": {"cpu_brute_force_matcher": True}},
    device=p.Device.cpu,
)
models = p.incremental_mapping(work / "database.db", a.images, work / "sparse")
if not models:
    raise RuntimeError(
        "COLMAP found no usable reconstruction; check coverage and images"
    )
k = max(models, key=lambda k: models[k].num_reg_images())
p.undistort_images(a.output, work / "sparse" / str(k), a.images, num_threads=4)
s = a.output / "sparse"
dest = s / "0"
dest.mkdir(exist_ok=True)
for f in list(s.glob("*.bin")):
    shutil.copy2(f, dest / f.name)
m = p.Reconstruction(dest)
m.write_text(dest)
(a.output / "colmap_manifest.json").write_text(
    json.dumps(
        {
            "registered": m.num_reg_images(),
            "points": m.num_points3D(),
            "seconds": time.time() - t,
            "scale": "arbitrary",
        },
        indent=2,
    )
)
print("COLMAP scene ready", a.output)
