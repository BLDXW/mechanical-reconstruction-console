import argparse, pathlib, subprocess, os, sys
from settings import ROOT
from settings import ENV

REPO = ROOT / "2d-sugar"


def run(cmd, cwd=None):
    print(subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


p = argparse.ArgumentParser(
    description="Local reconstruction stage launcher; no automatic prior substitution."
)
p.add_argument("stage", choices=["check", "train2d", "mesh", "refine", "fa", "fa-test"])
p.add_argument("--scene", type=pathlib.Path)
p.add_argument("--model", type=pathlib.Path)
p.add_argument("--mesh", type=pathlib.Path)
p.add_argument("--output", type=pathlib.Path)
p.add_argument("--frames", type=pathlib.Path)
p.add_argument("--iterations", type=int, default=30000)
p.add_argument("--voxel-size", type=float, default=0.004)
p.add_argument(
    "--priors",
    action="store_true",
    help="Only use when required Metric3D prior files already exist",
)
a = p.parse_args()
py = ENV / "sugar/python.exe"


def need(*fields):
    for f in fields:
        if getattr(a, f) is None:
            p.error("--" + f + " is required")


if a.stage == "check":
    run(
        [
            py,
            "-c",
            "import torch,pytorch3d,kornia,nvdiffrast.torch; from pytorch3d import _C; from diff_gaussian_rasterization import _C; from diff_surfel_rasterization import _C; from simple_knn._C import distCUDA2; print('CUDA',torch.cuda.is_available()); print(distCUDA2(torch.rand(32,3,device='cuda')).shape)",
        ]
    )
    run([py, REPO / "gaussian_splatting_2d/train.py", "--help"], REPO)
    run([py, REPO / "train_sugar.py", "--help"], REPO)
    run([py, "-c", 'import ogcad.fa_local; print("FA import OK")'])
elif a.stage == "train2d":
    need("scene", "model")
    if not (a.scene / "images").is_dir() or not (a.scene / "sparse/0").is_dir():
        p.error("scene must contain images/ and sparse/0/ (COLMAP)")
    if a.priors and not (a.scene / "metric3d_prior_manifest.json").exists():
        p.error("run ogcad.metric first")
    if a.model.exists() and any(a.model.iterdir()):
        p.error("model output must be new/empty to avoid overwriting")
    run(
        [
            py,
            REPO / "gaussian_splatting_2d/train.py",
            "-s",
            a.scene.resolve(),
            "-m",
            a.model.resolve(),
            "--iterations",
            a.iterations,
            "--save_iterations",
            a.iterations,
            "--test_iterations",
            "-1",
            "-r",
            "4",
            "--initialization_prior",
            "monocular_depth_normal" if a.priors else "",
        ],
        REPO,
    )
elif a.stage == "mesh":
    need("scene", "model")
    run(
        [
            py,
            REPO / "gaussian_splatting_2d/render.py",
            "-s",
            a.scene.resolve(),
            "-m",
            a.model.resolve(),
            "--iteration",
            a.iterations,
            "--depth_ratio",
            "1.0",
            "--voxel_size",
            a.voxel_size,
            "--sdf_trunc",
            a.voxel_size * 4,
        ],
        REPO,
    )
elif a.stage == "refine":
    need("scene", "model", "mesh", "output")
    for path in (a.scene, a.model, a.mesh, a.output):
        if not str(path).isascii():
            p.error(
                "refine requires ASCII work paths, e.g. D:/reconstruction-work; see interface test notes"
            )
    run(
        [
            py,
            REPO / "train_sugar.py",
            "-s",
            a.scene.resolve(),
            "-c",
            a.model.resolve().as_posix() + "/",
            "-i",
            a.iterations,
            "-m",
            a.mesh.resolve().as_posix(),
            "-o",
            a.output.resolve().as_posix() + "/",
        ],
        REPO,
    )
elif a.stage == "fa":
    need("frames", "output")
    run(
        [
            py,
            "-m",
            "ogcad",
            "fuse",
            "--input",
            a.frames.resolve(),
            "--output",
            a.output.resolve(),
            "--voxel-size",
            a.voxel_size,
            "--truncation",
            a.voxel_size * 5,
        ]
    )
elif a.stage == "fa-test":
    run(
        [
            py,
            "-m",
            "unittest",
            "discover",
            "-s",
            "ogcad/fa_local/tests",
            "-t",
            ".",
            "-q",
        ],
        ROOT.parent / "OG-CAD",
    )
