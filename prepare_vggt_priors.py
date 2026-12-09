"""Build VGGT same-scale priors and single-view seed observations (not SfM tracks)."""
import argparse,pathlib,json,numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--scene',type=pathlib.Path,required=True);a=p.parse_args();s=a.scene
if (s/'vggt_prior_manifest.json').exists():p.error('already adapted; use a fresh exported scene')
pts=[];cols=[];norms=[];tracks=[];obs={};ids=[]
for i,f in enumerate(sorted((s/'frames').glob('*.npz'))):
 z=np.load(f);d=z['depth'].astype(float);K=z['K'];T=z['c2w'];h,w=d.shape;y,x=np.mgrid[:h,:w];P=(np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T)*d[...,None]
 n=np.cross(np.gradient(P,axis=1),np.gradient(P,axis=0));length=np.linalg.norm(n,axis=-1);valid=np.isfinite(d)&(d>0)&(length>1e-8)
 # Require a full valid neighbourhood, and reject large relative depth jumps.
 valid[0]=False;valid[-1]=False;valid[:,0]=False;valid[:,-1]=False
 for axis in (0,1):
  for shift in (-1,1):valid &= (np.roll(d,shift,axis)>0)&(np.abs(np.roll(d,shift,axis)-d)<.05*np.maximum(d,1e-8))
 n=np.divide(n,length[...,None],out=np.zeros_like(n),where=length[...,None]>1e-8);n[(n*P).sum(-1)>0]*=-1;n[~valid]=0
 name=f'{i:04d}';ids.append(i+1)
 for folder,val in [('estimated_dense_depth',np.where(valid,d,0)),('estimated_dense_normal',n),('vggt_valid_masks',valid)]:
  (s/folder).mkdir(exist_ok=True);np.save(s/folder/(name+'.npy'),val.astype('float32'))
 rgb=np.asarray(Image.open(s/'images'/(name+'.png')).convert('RGB'));ys,xs=np.where(valid & (x%4==0)&(y%4==0));obs[i+1]=[]
 if not len(xs):raise ValueError('no valid priors in '+name)
 for yy,xx in zip(ys,xs):
  pid=len(pts)+1;idx=len(obs[i+1]);pts.append(P[yy,xx]@T[:3,:3].T+T[:3,3]);cols.append(rgb[yy,xx]);norms.append(n[yy,xx]@T[:3,:3].T);tracks.append((i+1,idx));obs[i+1].append(f'{xx} {yy} {pid}')
sp=s/'sparse/0';lines=(sp/'images.txt').read_text().splitlines();headers=[line for line in lines if line.strip() and len(line.split())==10 and line.split()[-1].endswith('.png')]
if len(headers)!=len(ids):raise ValueError('camera/image mapping mismatch')
for filename in ('images.txt','points3D.txt','points3D.ply'):
 src=sp/filename;backup=sp/(filename+'.before_vggt_priors')
 if backup.exists():raise ValueError('backup exists: '+str(backup))
 backup.write_bytes(src.read_bytes())
(sp/'images.txt').write_text(''.join(h+'\n'+' '.join(obs[int(h.split()[0])])+'\n' for h in headers))
(sp/'points3D.txt').write_text(''.join(f'{j+1} {v[0]} {v[1]} {v[2]} {int(c[0])} {int(c[1])} {int(c[2])} 0 {tr[0]} {tr[1]}\n' for j,(v,c,tr) in enumerate(zip(pts,cols,tracks))))
with (sp/'points3D.ply').open('w') as f:
 f.write('ply\nformat ascii 1.0\nelement vertex '+str(len(pts))+'\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
 for v,n,c in zip(pts,norms,cols):f.write(' '.join(map(str,[*v,*n,*map(int,c)]))+'\n')
(s/'vggt_prior_manifest.json').write_text(json.dumps({'source':'VGGT','same_scale':True,'metric_scale':False,'seed_observations':'single-view backprojections, not SfM correspondences','normal_convention':'OpenCV camera space, facing camera','points':len(pts)},indent=2))
print('VGGT priors exported:',len(pts),'seed points')
