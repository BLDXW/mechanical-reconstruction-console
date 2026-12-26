from pathlib import Path
import sys
import numpy as np


def infer(config, image_dir, output):
    import torch

    sys.path.insert(0, config["vggt"])
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from ogcad.fa_local import export_render

    paths = sorted(
        p
        for p in Path(image_dir).iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if len(paths) < 2:
        raise ValueError("At least two images required")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU inference requires a configured CUDA torch environment")
    # Do not impose a guessed VRAM limit; CUDA reports actual allocation failures.
    model = VGGT()
    model.load_state_dict(
        torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    )
    model = model.eval().cuda()
    images = load_and_preprocess_images([str(p) for p in paths]).cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        pred = model(images)
    extr, K = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    from ogcad.scene import build_scene

    build_scene(
        images.permute(0, 2, 3, 1).float().cpu().numpy(),
        pred["depth"][0, ..., 0].float().cpu().numpy(),
        pred["depth_conf"][0].float().cpu().numpy(),
        extr[0].float().cpu().numpy(),
        K[0].float().cpu().numpy(),
        config["scene"],
        training_size=config.get("training_size"),
    )
    for i, path in enumerate(paths):
        depth = pred["depth"][0, i, ..., 0].float().cpu().numpy()
        conf = pred["depth_conf"][0, i].float().cpu().numpy()
        # VGGT confidence is unbounded; use it only as a binary reliability gate.
        depth = np.where(conf >= 5, depth, 0)
        export_render(
            output / f"{i:05d}.npz",
            depth_z=depth,
            K=K[0, i],
            w2c=extr[0, i],
            view_id=path.name,
            confidence=(conf >= 5).astype(float),
        )
