"""Author 2D-SuGaR renderer -> FA frame NPZ. Run using sugar Python."""
import pathlib,sys,argparse
import numpy as np
import torch
from settings import ROOT
sys.path.insert(0,str(ROOT/'2d-sugar/gaussian_splatting_2d'))
from arguments import ModelParams,PipelineParams,get_combined_args
from scene import Scene
from gaussian_renderer import GaussianModel,render
p=argparse.ArgumentParser();mp=ModelParams(p,sentinel=True);pp=PipelineParams(p)
p.add_argument('--iteration',type=int,default=-1);p.add_argument('--output',required=True);p.add_argument('--alpha-min',type=float,default=.7)
a=get_combined_args(p);dest=pathlib.Path(a.output)
if dest.exists() and any(dest.iterdir()):p.error('output must be new/empty')
dest.mkdir(parents=True,exist_ok=True);ds=mp.extract(a);pipe=pp.extract(a);pipe.depth_ratio=1.
g=GaussianModel(ds.sh_degree);s=Scene(ds,g,load_iteration=a.iteration,shuffle=False);bg=torch.tensor([1,1,1] if ds.white_background else [0,0,0],device='cuda',dtype=torch.float32)
with torch.no_grad():
 for idx,cam in enumerate(s.getTrainCameras()):
  r=render(cam,g,pipe,bg);d=r['surf_depth'].squeeze().cpu().numpy();alpha=r['rend_alpha'].squeeze().cpu().numpy();n=r['rend_normal'].permute(1,2,0).cpu().numpy()
  valid=np.isfinite(d)&(d>0)&np.isfinite(alpha)&(alpha>=a.alpha_min);d=np.where(valid,d,0);norm=np.linalg.norm(n,axis=-1,keepdims=True);n=np.divide(n,norm,out=np.zeros_like(n),where=norm>1e-8);n[~valid]=0
  # Transposed OpenCV world-to-camera matrix as used by the author Camera class.
  w2c=cam.world_view_transform.T.cpu().numpy();h,w=d.shape
  K=np.array([[w/(2*np.tan(cam.FoVx/2)),0,w/2],[0,h/(2*np.tan(cam.FoVy/2)),h/2],[0,0,1]])
  np.savez_compressed(dest/f'{idx:05d}.npz',depth=d,K=K,c2w=np.linalg.inv(w2c),view_id=str(cam.image_name),normals=n,opacity=np.clip(alpha,0,1),confidence=valid.astype('float32'))
print('exported',dest)
