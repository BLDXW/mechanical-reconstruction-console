"""Run only the native FA local stage; input must be one matched TSDF mesh/render set."""
import argparse,json
from pathlib import Path
from . import VERSION, run, extract_features
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version",action="version",version=VERSION+" (native module)")
    p.add_argument("--mesh",required=True); p.add_argument("--frames",required=True)
    p.add_argument("--voxel-size",type=float,required=True); p.add_argument("--out",required=True)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--features",help="VCM NPZ from the exact same input frames")
    g.add_argument("--no-vcm",action="store_true",help="mesh and raw observations only")
    p.add_argument("--proposal",choices=["fused","vcm_hard"],default="fused")
    p.add_argument("--localizer",choices=["legacy","unsigned","coarse_fine"],default="coarse_fine")
    p.add_argument("--max-candidates",type=int,default=2048)
    p.add_argument("--max-vcm-points",type=int,default=12000)
    p.add_argument("--vcm-samples",type=int,default=4096)
    a=p.parse_args(argv)
    d=Path(a.out)
    if a.voxel_size<=0 or a.max_candidates<1 or a.max_vcm_points<20 or a.vcm_samples<1:
        p.error("positive sizes and valid budgets required")
    if a.no_vcm and (a.proposal=="vcm_hard" or a.localizer=="legacy"):p.error("this mode requires VCM")
    if not Path(a.mesh).is_file() or not list(Path(a.frames).glob("*.npz")):p.error("matched mesh and frames required")
    if a.features and not Path(a.features).is_file():p.error("feature cache missing")
    d.mkdir(parents=True,exist_ok=False)
    features=a.features
    if features is None and not a.no_vcm:
        features=extract_features(a.frames,a.voxel_size,d/"features",max_vcm_points=a.max_vcm_points,vcm_samples=a.vcm_samples)
    report=run(a.mesh,a.frames,features,a.voxel_size,d/"local",a.proposal,a.localizer,a.max_candidates)
    print("FA_LOCAL_OK",json.dumps(report["correction"]),flush=True)
if __name__=="__main__":main()
