"""VGGT multi-view inference -> resized images, COLMAP text + PLY, aligned FA NPZ.
No metric scale recovery. Not a Metric3D-prior replacement.
"""
import argparse,pathlib,sys,json
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from settings import ROOT
sys.path.insert(0,str(ROOT/'vggt-main'))
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
p=argparse.ArgumentParser();p.add_argument('--images',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--size',type=int,default=224);p.add_argument('--max-views',type=int,default=4);a=p.parse_args()
if a.size%14:p.error('size must be divisible by 14')
if a.output.exists() and any(a.output.iterdir()):p.error('output must be new/empty')
files=sorted(f for f in a.images.iterdir() if f.suffix.lower() in ['.png','.jpg','.jpeg'])
if not 2<=len(files)<=a.max_views:p.error('use 2..max-views images; all views must be inferred jointly')
x=load_and_preprocess_images([str(f) for f in files]);x=torch.nn.functional.interpolate(x,size=(a.size,a.size),mode='bilinear',align_corners=False)
m=VGGT();m.load_state_dict(torch.load(ROOT/'VGGT-1B-model.pt',map_location='cpu'));m=m.eval().cuda()
with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):out=m(x.cuda()); E,K=pose_encoding_to_extri_intri(out['pose_enc'],x.shape[-2:])
E=E[0].float().cpu().numpy();K=K[0].float().cpu().numpy();D=out['depth'][0,...,0].float().cpu().numpy();C=out['depth_conf'][0].float().cpu().numpy()
sparse=a.output/'sparse/0';sparse.mkdir(parents=True);(a.output/'images').mkdir();frames=a.output/'frames';frames.mkdir()
pts=[];colors=[];cams=[];images=[]
for i,f in enumerate(files):
 rgb=(x[i].permute(1,2,0).numpy()*255).clip(0,255).astype('uint8');name=f'{i:04d}.png';Image.fromarray(rgb).save(a.output/'images'/name)
 h,w=D[i].shape;T=np.eye(4);T[:3]=E[i];W=np.linalg.inv(T);q=Rotation.from_matrix(E[i,:3,:3]).as_quat();q=q[[3,0,1,2]]
 cams.append(f'{i+1} PINHOLE {w} {h} '+ ' '.join(map(str,[K[i,0,0],K[i,1,1],K[i,0,2],K[i,1,2]])))
 images.append(' '.join(map(str,[i+1,*q,*E[i,:,3],i+1,name]))+'\n')
 valid=np.isfinite(D[i])&(D[i]>0)&np.isfinite(C[i]);valid &= C[i]>=np.quantile(C[i][valid],.5)
 depth=np.where(valid,D[i],0);np.savez_compressed(frames/f'{i:04d}.npz',depth=depth,K=K[i],c2w=W,view_id=str(i),confidence=valid.astype('float32'))
 yy,xx=np.mgrid[:h:4,:w:4];ok=valid[yy,xx];uv=np.stack([xx[ok],yy[ok],np.ones(ok.sum())],-1);xyz=(uv@np.linalg.inv(K[i]).T)*D[i,yy[ok],xx[ok],None];pts.extend(xyz@W[:3,:3].T+W[:3,3]);colors.extend(rgb[yy[ok],xx[ok]])
(sparse/'cameras.txt').write_text('\n'.join(cams)+'\n');(sparse/'images.txt').write_text('\n'.join(images)+'\n');(sparse/'points3D.txt').write_text(''.join(f'{j+1} {v[0]} {v[1]} {v[2]} {int(c[0])} {int(c[1])} {int(c[2])} 0\n' for j,(v,c) in enumerate(zip(pts,colors))))
with (sparse/'points3D.ply').open('w') as f:
 f.write('ply\nformat ascii 1.0\nelement vertex '+str(len(pts))+'\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
 for v,c in zip(pts,colors):f.write(f'{v[0]} {v[1]} {v[2]} 0 0 0 {int(c[0])} {int(c[1])} {int(c[2])}\n')
(a.output/'adapter.json').write_text(json.dumps({'scale':'arbitrary','size':a.size,'views':len(files),'confidence':'median-filtered binary validity; not calibrated','priors':'none'},indent=2))
print('exported',a.output)
