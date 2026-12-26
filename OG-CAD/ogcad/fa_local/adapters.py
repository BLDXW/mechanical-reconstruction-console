"""Explicit NumPy / torch-tensor export boundary for upstream renderers.
No import or training of VGGT / 2DGS is performed here.
"""
from pathlib import Path
import numpy as np
from .frame import Frame

def array(value):
    if hasattr(value,'detach'): value=value.detach().cpu().numpy()
    return np.asarray(value)

def export_render(path, *, depth_z, K, w2c, view_id, normals=None,
                  normal_space='world', confidence=None, opacity=None, features=None,
                  background_depth=None, background_confidence=None, foreground_mask=None):
    """Write one validated NPZ frame. Depth and cameras must already share scale.
    depth_z: H,W or 1,H,W camera-z; normals: H,W,3 or 3,H,W.
    w2c: OpenCV world-to-camera 3x4 or 4x4 (NOT OpenGL).
    """
    depth=array(depth_z)
    if depth.ndim==3 and depth.shape[0]==1: depth=depth[0]
    K=array(K); extr=array(w2c)
    if extr.shape==(3,4): extr=np.vstack([extr,[0.,0.,0.,1.]])
    if extr.shape!=(4,4): raise ValueError('w2c must be 3x4 or 4x4')
    c2w=np.linalg.inv(extr)
    kwargs={}
    if normal_space not in ('world','camera'): raise ValueError('normal_space must be world or camera')
    if normals is not None:
        n=array(normals)
        if n.shape==(3,*depth.shape): n=np.moveaxis(n,0,-1)
        if normal_space=='camera': n=n@c2w[:3,:3].T
        kwargs['normals']=n
    for name,val in [('confidence',confidence),('opacity',opacity),('features',features),('background_depth',background_depth),('background_confidence',background_confidence)]:
        if val is not None:
            a=array(val)
            if a.shape==(1,*depth.shape): a=a[0]
            kwargs[name]=a
    # Validate and normalize orientation before writing the actual interchange file.
    f=Frame(depth,K,c2w,str(view_id),**kwargs)
    if foreground_mask is not None:
        f=apply_foreground_mask(f,foreground_mask)
    payload={k:getattr(f,k) for k in ('depth','K','c2w','normals','confidence','opacity','features','background_depth','background_confidence')}
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,view_id=f.view_id,**payload)
    return path

def pointmap_to_depth_z(points_world, w2c):
    """VGGT world pointmap -> camera-z; not an independent observation source.
    Use only if its scale and cameras agree. Nonfinite / behind-camera -> zero.
    """
    points=array(points_world); extr=array(w2c)
    if points.ndim!=3 or points.shape[-1]!=3: raise ValueError('pointmap must be H,W,3')
    if extr.shape not in ((3,4),(4,4)): raise ValueError('w2c must be 3x4 or 4x4')
    camera=points@extr[:3,:3].T+extr[:3,3]
    z=camera[...,2]
    return np.where(np.isfinite(camera).all(-1)&(z>0),z,0.)


def apply_foreground_mask(frame, mask):
    """Remove background evidence using an already aligned binary mask.

    The camera/resize mapping is the caller's responsibility. A masked pixel
    is not a depth observation of free space; do not invent a background return.
    """
    m=array(mask)
    if m.shape==(1,*frame.depth.shape):m=m[0]
    if m.shape!=frame.depth.shape or not np.isin(m,[False,True]).all():
        raise ValueError('foreground_mask must be a binary H,W mask aligned to depth')
    m=m.astype(bool)
    return Frame(np.where(m,frame.depth,0),frame.K,frame.c2w,frame.view_id,
                 normals=frame.normals,confidence=np.where(m,frame.confidence,0),
                 opacity=np.where(m,frame.opacity,0),features=np.where(m,frame.features,0),
                 background_depth=np.where(m,frame.background_depth,0),
                 background_confidence=np.where(m,frame.background_confidence,0))
