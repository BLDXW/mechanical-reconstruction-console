"""Invoke real upstream joint refinement; replace its normal loss in memory only."""


def run(c, out):
    import sys, json, os
    from pathlib import Path
    from types import SimpleNamespace as NS

    sys.path.insert(0, c["sugar"])
    # Upstream uses relative asset/config paths; this is an isolated worker process.
    os.chdir(c["sugar"])
    import sugar_trainers.refine as refine
    from sugar_extractors.refined_mesh import (
        extract_mesh_and_texture_from_refined_sugar,
    )
    from ogcad.loss import make_loss

    if c.get("feature_loss", False):
        refine.mesh_normal_consistency = make_loss(
            c.get("sharp_angle", 35), c.get("sharp_weight", 0.02)
        )
    args = dict(
        scene_path=Path(c["scene"]).as_posix() + "/",
        checkpoint_path=Path(c["model"]).as_posix() + "/",
        mesh_path=Path(c["mesh"]).as_posix(),
        output_dir=str(out),
        iteration_to_load=c["iterations"],
        normal_consistency_factor=c.get("normal_weight", 0.1),
        gaussians_per_triangle=1,
        n_vertices_in_fg=1000000,
        refinement_iterations=c.get("refine_iterations", 8000),
        bboxmin=None,
        bboxmax=None,
        export_ply=False,
        eval=False,
        gpu=0,
        white_background=False,
    )
    checkpoint = refine.refined_training(NS(**args))
    args.update(
        refined_model_path=Path(checkpoint).as_posix(),
        mesh_output_dir=str(out),
        n_gaussians_per_surface_triangle=1,
        square_size=8,
        postprocess_mesh=False,
        postprocess_density_threshold=0.1,
        postprocess_iterations=5,
    )
    result = extract_mesh_and_texture_from_refined_sugar(NS(**args))
    if not Path(result).is_file():
        raise RuntimeError("Missing refined mesh")
    Path(out, "result.json").write_text(
        json.dumps({"checkpoint": str(checkpoint), "mesh": str(result)}, indent=2)
    )
