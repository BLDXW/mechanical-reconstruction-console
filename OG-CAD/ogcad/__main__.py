import argparse, json, sys, subprocess, shutil
from pathlib import Path
from .pipeline import ROOT, load, env, checkpoint, stages, main as experiment


def preflight(c, full):
    checks = {}

    def probe(name, kind, code, cwd=ROOT):
        py = c["python"][kind]
        try:
            r = subprocess.run(
                [py, "-c", code], env=env(), cwd=cwd, capture_output=True
            )
            checks[name] = r.returncode == 0
            if r.returncode:
                print(r.stderr.decode("utf8", "replace")[-1400:], file=sys.stderr)
        except OSError as exc:
            checks[name] = False
            print(exc, file=sys.stderr)

    probe(
        "native",
        "cpu",
        "import open3d,trimesh,skimage,ogcad.fa_local,ogcad.curves,ogcad.export",
    )
    root = Path(c["run"])
    disk = next(x for x in [root, *root.parents] if x.exists())
    checks["disk"] = shutil.disk_usage(disk).free >= c.get("min_free_gb", 2) * 1024**3
    if full:
        seq = stages(c)
        if "colmap" in seq:
            checks["images"] = (
                sum(
                    p.suffix.lower() in (".jpg", ".jpeg", ".png")
                    for p in Path(c["images"]).glob("*")
                )
                >= 3
            )
            probe("colmap", "colmap", "import pycolmap")
        elif "vggt" in seq:
            checks["images"] = (
                sum(
                    p.suffix.lower() in (".jpg", ".jpeg", ".png")
                    for p in Path(c["images"]).glob("*")
                )
                >= 2
            )
            checks["weights"] = Path(c["checkpoint"]).is_file()
            probe(
                "vggt",
                "vggt",
                'from vggt.models.vggt import VGGT;import torch;torch.zeros(1,device="cuda")',
                c["vggt"],
            )
        elif c["source"] == "frames":
            files = list((root / "render").glob("*.npz"))
            checks["frames"] = len(files) >= 2 and len(files) == c.get(
                "views", len(files)
            )
        else:
            checks["scene"] = all(
                (Path(c["scene"]) / x).is_dir() for x in ("images", "sparse/0")
            )
        if c["source"] == "checkpoint":
            checks["checkpoint"] = (
                checkpoint(c).is_file()
                and (Path(c["model"]) / "cameras.json").is_file()
            )
        if "metric" in seq:
            checks["metric"] = all(
                (Path(c["metric_root"]) / x).exists()
                for x in [
                    "Metric3D-weights/metric_depth_vit_giant2_800k.pth",
                    "Metric3D/mono",
                    "metric-packages",
                ]
            )
        if "render" in seq or "refine" in seq:
            probe(
                "cuda",
                "sugar",
                'import torch,pytorch3d._C,diff_surfel_rasterization._C,diff_gaussian_rasterization._C,nvdiffrast.torch;from simple_knn._C import distCUDA2;print(distCUDA2(torch.rand(32,3,device="cuda")).shape);import sugar_trainers.refine,sugar_extractors.refined_mesh',
                c["sugar"],
            )
            probe(
                "render",
                "sugar",
                "from scene import Scene;from gaussian_renderer import render;from utils.mesh_utils import to_cam_open3d;import ogcad.fa_local",
                Path(c["sugar"]) / "gaussian_splatting_2d",
            )
        if "evaluate" in seq:
            from .evaluate import inputs

            try:
                inputs(c)
            except (KeyError, ValueError, OSError) as exc:
                checks["dtu"] = False
                print(exc, file=sys.stderr)
            else:
                checks["dtu"] = True
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


def main():
    if sys.argv[1:2] == ["experiment"]:
        return experiment(sys.argv[2:])
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            "doctor",
            "preflight",
            "demo",
            "fuse",
            "render",
            "vggt",
            "evaluate",
            "cleanup",
        ],
    )
    p.add_argument("--config", default=str(ROOT / "configs/pipeline.json"))
    p.add_argument("--input")
    p.add_argument("--output")
    p.add_argument("--voxel-size", type=float)
    p.add_argument("--truncation", type=float)
    p.add_argument("--scene")
    p.add_argument("--model")
    p.add_argument("--iteration", type=int)
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    c = load(a.config)
    if a.stage in ("doctor", "preflight"):
        return preflight(c, a.stage == "preflight")
    if a.stage == "evaluate":
        return experiment(["--config", a.config, "--from-stage", "evaluate"])
    if a.stage == "cleanup":
        root = Path(c["run"]).resolve()
        status = json.loads((root / "status.json").read_text())
        if not all(status.get(k, {}).get("state") == "complete" for k in stages(c)):
            p.error("Incomplete experiment")
        for x in sorted((root / "render").glob("*.npy")):
            if (
                x.resolve().parent != root / "render"
                or not x.with_suffix(".npz").is_file()
            ):
                continue
            if len(x.stem) != 5 or not x.stem.isdigit() or x.is_symlink():
                continue
            if status.get("render", {}).get("files", {}).get(str(x)) != [
                x.stat().st_size,
                x.stat().st_mtime_ns,
            ]:
                continue
            print(x)
            if a.apply:
                x.unlink()
        return
    if a.stage != "demo" and not a.output:
        p.error("--output required")
    out = Path(a.output or ROOT / "runs/demo041").resolve()
    if out.exists() and any(out.iterdir()):
        p.error("Choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "render":
        from .render import run

        if not a.scene or not a.model or not a.iteration:
            p.error("scene, model, iteration required")
        run(dict(c, scene=a.scene, model=a.model, iterations=a.iteration), out)
        return
    if a.stage == "demo":
        from .fusion import demo

        return demo(out)
    if not a.input:
        p.error("--input required")
    if a.stage == "vggt":
        from .vggt import infer

        return infer(dict(c, scene=str(out / "scene")), a.input, out)
    from .fusion import baseline, local

    cfg = c["fusion"]
    if a.voxel_size is not None:
        cfg.update(voxel_size=a.voxel_size, truncation=5 * a.voxel_size)
    if a.truncation is not None:
        cfg["truncation"] = a.truncation
    baseline(a.input, out, cfg)
    local(out / "baseline.ply", a.input, out, cfg)


if __name__ == "__main__":
    main()
