"""Isolated stages, with persistent logs and artifact-checked resume."""

import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    c = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    for key in (
        "sugar",
        "vggt",
        "checkpoint",
        "images",
        "run",
        "model",
        "scene",
        "metric_root",
        "mask_dir",
        "gt",
        "dtu",
        "alignment",
    ):
        if c.get(key):
            c[key] = str((ROOT / c[key]).resolve())
    for key, value in c.get("python", {}).items():
        if Path(value).parent != Path("."):
            c["python"][key] = str((ROOT / value).resolve())
    for key, sub in [("scene", "scene"), ("model", "gaussians")]:
        c.setdefault(key, str(Path(c["run"]) / sub))
    if c["fusion"].get("cache_dir"):
        c["fusion"]["cache_dir"] = str((ROOT / c["fusion"]["cache_dir"]).resolve())
    if "views" in c:
        c["fusion"]["views"] = c["views"]
    if c["source"] in ("metric", "colmap") and "metric_sugar" in c:
        c["sugar"] = str((ROOT / c["metric_sugar"]).resolve())
    return c


def stages(c):
    seq = {
        "vggt": ["vggt", "train"],
        "metric": ["metric", "train"],
        "colmap": ["colmap", "metric", "train"],
        "scene": ["train"],
        "checkpoint": [],
        "frames": [],
    }[c["source"]].copy()
    if c["source"] != "frames":
        seq.append("render")
    seq.append("fuse")
    seq.extend(
        {
            "baseline": [],
            "local": ["local"],
            "joint": ["local", "refine"],
            "baseline_joint": ["refine"],
        }[c["mode"]]
    )
    if c.get("curves"):
        seq.insert(seq.index("refine") if "refine" in seq else len(seq), "curves")
    return seq + ["export"] + (["evaluate"] if c.get("evaluate") else [])


def mesh(c, final=True):
    root = Path(c["run"])
    seq = stages(c)
    if final and "refine" in seq:
        return Path(json.loads((root / "refine/result.json").read_text())["mesh"])
    if "curves" in seq:
        return root / "curves/curves.ply"
    return root / ("local/selected.ply" if "local" in seq else "fuse/baseline.ply")


def checkpoint(c):
    return Path(c["model"]) / f"point_cloud/iteration_{c['iterations']}/point_cloud.ply"


def worker(stage, c, out):
    root = Path(c["run"])
    frames = root / "render"
    if stage == "vggt":
        from .vggt import infer

        infer(c, c["images"], out)
    elif stage == "colmap":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ogcad.colmap",
                "--images",
                c["images"],
                "--output",
                c["scene"],
            ],
            check=True,
        )
    elif stage == "metric":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ogcad.metric",
                "--root",
                c["metric_root"],
                "--sugar",
                c["sugar"],
                "--scene",
                c["scene"],
            ],
            check=True,
        )
    elif stage == "train":
        if Path(c["model"]).exists() and any(Path(c["model"]).iterdir()):
            raise FileExistsError("Use source=checkpoint for an existing model")
        n = str(c["iterations"])
        subprocess.run(
            [
                sys.executable,
                "gaussian_splatting_2d/train.py",
                "-s",
                c["scene"],
                "-m",
                c["model"],
                "--iterations",
                n,
                "--save_iterations",
                n,
                "--test_iterations",
                "-1",
                "--resolution",
                str(c.get("resolution", 1)),
                "--initialization_prior",
                c.get(
                    "initialization_prior",
                    "monocular_depth_normal" if "metric" in stages(c) else "",
                ),
                "--lambda_normal_prior",
                str(c.get("normal_prior_weight", 0.1)),
            ],
            cwd=c["sugar"],
            check=True,
        )
    elif stage == "render":
        from .render import run

        run(c, out)
    elif stage == "fuse":
        from .fusion import baseline

        baseline(frames, out, c["fusion"])
    elif stage == "local":
        from .fusion import local

        local(root / "fuse/baseline.ply", frames, out, c["fusion"])
    elif stage == "curves":
        from .curves import process

        process(
            mesh(dict(c, curves=False), False),
            out,
            c.get("sharp_angle", 35),
            c.get("curve_tolerance", 0.002),
        )
    elif stage == "refine":
        from .refine import run

        run(dict(c, mesh=str(mesh(c, False))), out)
    elif stage == "export":
        from .export import export
        import trimesh

        m = trimesh.load(str(mesh(c)), force="mesh", process=False)
        m.export(str(out / "final.ply"))
        export(out / "final.ply", out, c["millimeters_per_unit"])
        quality = dict(
            vertices=len(m.vertices),
            faces=len(m.faces),
            watertight=bool(m.is_watertight),
            winding_consistent=bool(m.is_winding_consistent),
            degenerate_faces=int((m.area_faces < 1e-14).sum()),
            self_intersections="not_checked",
            millimeters_per_unit=c["millimeters_per_unit"],
        )
        (out / "quality.json").write_text(json.dumps(quality, indent=2))
    elif stage == "evaluate":
        from .evaluate import evaluate

        evaluate(c, out)


def artifacts(stage, c):
    out = Path(c["run"]) / stage
    if stage == "train":
        return [checkpoint(c), Path(c["model"]) / "cameras.json"]
    if stage == "refine":
        return [
            mesh(c),
            Path(json.loads((out / "result.json").read_text())["checkpoint"]),
        ]
    if stage == "colmap":
        return [Path(c["scene"]) / "colmap_manifest.json"]
    if stage == "metric":
        return [Path(c["scene"]) / "metric3d_prior_manifest.json"]
    if stage in ("vggt", "render"):
        files = sorted(out.glob("*.npz"))
        if len(files) < 2 or len(files) != c.get("views", len(files)):
            raise ValueError("Missing views")
        return files + (
            [x.with_suffix(".npy") for x in files]
            if stage == "render"
            else [Path(c["scene"]) / "sparse/0/images.txt"]
        )
    return [
        out / x
        for x in dict(
            fuse=["baseline.ply"],
            local=["selected.ply", "selection.json"],
            curves=["curves.ply"],
            export=["mesh.stl", "mesh.3mf", "quality.json", "final.ply"],
            evaluate=["metrics.json"],
        )[stage]
    ]


def stamp(files):
    return {
        str(p): [p.stat().st_size, p.stat().st_mtime_ns]
        for p in files
        if p.is_file() and p.stat().st_size
    }


def env():
    return dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONNOUSERSITE="1",
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/pipeline.json"))
    for name in ("from-stage", "to-stage", "worker"):
        p.add_argument("--" + name)
    for name in ("plan", "resume"):
        p.add_argument("--" + name, action="store_true")
    a = p.parse_args(argv)
    path = Path(a.config).resolve()
    c = load(path)
    seq = stages(c)
    root = Path(c["run"])
    if a.worker:
        if a.worker not in seq:
            p.error("Inactive stage")
        out = root / a.worker
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(out)
        worker(a.worker, c, out)
        return
    selected = seq[
        seq.index(a.from_stage or seq[0]) : seq.index(a.to_stage or seq[-1]) + 1
    ]
    if not selected:
        p.error("Invalid stage range")
    if a.plan:
        print(" -> ".join(selected))
        return
    if selected[0] == seq[0] and not a.resume and not (root / "status.json").exists():
        from .__main__ import preflight

        preflight(c, True)
    root.mkdir(parents=True, exist_ok=True)
    state = root / "status.json"
    status = json.loads(state.read_text()) if state.exists() else {}
    key = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()

    def save():
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(state)

    for stage in selected:
        prior = status.get(stage, {})
        if prior.get("state") == "complete":
            if (
                a.resume
                and prior.get("config") == key
                and prior.get("files") == stamp(artifacts(stage, c))
            ):
                continue
            raise FileExistsError(
                f"{stage}: use --resume with unchanged inputs or a new run"
            )
        if shutil.disk_usage(root).free < c.get("min_free_gb", 2) * 1024**3:
            raise OSError("Insufficient disk space")
        kind = (
            "colmap"
            if stage == "colmap"
            else (
                "vggt"
                if stage == "vggt"
                else (
                    "sugar"
                    if stage in ["metric", "train", "render", "refine", "evaluate"]
                    else "cpu"
                )
            )
        )
        py = c.get("python", {}).get(kind, sys.executable)
        if (
            a.resume
            and prior.get("state") in ("running", "failed")
            and (root / stage).exists()
        ):
            if prior.get("config") != key:
                raise ValueError("Configuration changed")
            if prior.get("state") == "running":
                raise RuntimeError("Check the existing worker before restarting")
            if stage in ("train", "vggt", "metric", "colmap"):
                raise RuntimeError(
                    "Preserved partial scene/model. Use a new run or source=checkpoint"
                )
            (root / stage).rename(root / f"{stage}.failed-{time.time_ns()}")
        record = status[stage] = dict(state="running", started=time.time(), config=key)
        save()
        try:
            print(stage, flush=True)
            with (root / (stage + ".log")).open("ab") as log:
                subprocess.run(
                    [
                        py,
                        "-m",
                        "ogcad.pipeline",
                        "--config",
                        str(path),
                        "--worker",
                        stage,
                    ],
                    cwd=ROOT,
                    env=env(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            files = artifacts(stage, c)
            record["files"] = stamp(files)
            if len(record["files"]) != len(files):
                raise RuntimeError("Missing stage output")
            record["state"] = "complete"
        except BaseException as exc:
            record.update(state="failed", error=str(exc))
            raise
        finally:
            record["ended"] = time.time()
            save()


if __name__ == "__main__":
    main()
