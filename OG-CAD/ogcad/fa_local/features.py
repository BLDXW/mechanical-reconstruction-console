"""VCM feature evidence, independent of global TSDF fusion."""
from pathlib import Path
import json
from .frame import Frame
from .feature_detection import FeatureConfig, collect_frames, detect

def extract_features(frames, voxel_size, out, *, max_vcm_points=12000, vcm_samples=4096):
    paths=sorted(Path(frames).glob("*.npz"))
    if not paths: raise ValueError("No .npz frames")
    obs=collect_frames([Frame.load(x,i) for i,x in enumerate(paths)],spacing=voxel_size,stride=2,max_points=max_vcm_points,adaptive=True)
    cfg=FeatureConfig(spacing=obs.sampling["effective_spacing"],max_points=max_vcm_points,samples=vcm_samples,min_views=2)
    result=detect(obs,cfg)
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    result.save(out/"features.npz")
    (out/"feature_report.json").write_text(json.dumps(result.summary(),indent=2))
    return out/"features.npz"
