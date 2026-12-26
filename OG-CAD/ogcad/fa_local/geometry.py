"""FA v0.4-local: baseline-anchored, evidence-gated feature correction.
Experimental. Geometry-only residual on a matching traditional TSDF mesh.
Does not replace its scalar field, delete cells, fill holes or alter faces.
"""
from dataclasses import dataclass
import argparse,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

@dataclass
class Anchor:
    point: np.ndarray
    normals: np.ndarray  # (2,3), backed by two independently supported planes
    offsets: np.ndarray  # n @ x = b
    confidence: float
    views: tuple


def unit(x):
    x=np.asarray(x,float);d=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,d,out=np.zeros_like(x),where=d>1e-12)


def median_weighted(x,w):
    i=np.argsort(x);x=x[i];w=w[i];return float(x[np.searchsorted(np.cumsum(w),.5*np.sum(w),side='left')])


def fit_anchor(point,normals,confidence,groups,h):
    """groups[side] = list of (view_id, projected_offsets, weights).
    A per-view summary prevents dense pixels from dominating sparse viewpoints.
    """
    p=np.asarray(point,float);N=unit(normals)
    if N.shape!=(2,3) or not np.isfinite(N).all() or not np.isfinite(p).all() or np.min(np.linalg.norm(N,axis=1))<.99:return None
    angle=np.degrees(np.arccos(np.clip(N[0]@N[1],-1,1)))
    if not 30<=angle<=150 or confidence<.45:return None
    offsets=[];counts=[]
    for side in groups:
        med=[];ids=set()
        for view,x,w in side:
            x=np.asarray(x,float);w=np.asarray(w,float);keep=np.isfinite(x)&np.isfinite(w)&(w>0);x=x[keep];w=w[keep]
            if len(x)<3 or view in ids:continue
            mid=median_weighted(x,w);mad=median_weighted(np.abs(x-mid),w)
            if mad>.35*h:continue
            ids.add(view);med.append(mid)
        if len(med)<2:return None
        med=np.asarray(med);m=np.median(med);inliers=np.abs(med-m)<=.35*h
        if inliers.sum()<2 or inliers.mean()<2/3:return None
        offsets.append(float(np.median(med[inliers])));counts.append(int(inliers.sum()))
    offsets=np.array(offsets)
    try:a=p+N.T@np.linalg.solve(N@N.T,offsets-N@p)
    except np.linalg.LinAlgError:return None
    if np.linalg.norm(a-p)>1.5*h:return None
    return Anchor(a,N,offsets,float(np.clip(confidence,0,1)),tuple(counts))


def collect_anchors(feature_file,frames_dir,h):
    from .frame import Frame
    with np.load(feature_file,allow_pickle=False) as z:
        # Only VCM HARD_EDGE, not uncertain, curved or multi-plane junctions.
        valid=(z['labels']==1)&(z['confidence']>=.45)
        p=z['points'][valid];n=unit(np.stack([z['normal_plus'][valid],z['normal_minus'][valid]],axis=1));c=z['confidence'][valid]
    if not len(p):return [],{'feature_candidates':0,'accepted_anchors':0}
    finite=np.isfinite(p).all(1)&np.isfinite(n).all((1,2));p=p[finite];n=n[finite];c=c[finite]
    groups=[[[],[]] for _ in p];seen=set()
    files=sorted(Path(frames_dir).glob('*.npz'))
    if not files:raise ValueError('No frames found')
    for idx,path in enumerate(files):
        f=Frame.load(path,idx)
        if f.view_id in seen:raise ValueError('Duplicate view IDs')
        seen.add(f.view_id)
        v=f.points.reshape(-1,3);norm=f.normals.reshape(-1,3);conf=(f.confidence*f.opacity).reshape(-1)
        incidence=np.sum(norm*unit(f.c2w[:3,3]-v),axis=1)
        ok=f.valid.ravel()&(conf>=.30)&(incidence>=.20)&np.isfinite(v).all(1)&np.isfinite(norm).all(1)
        v=v[ok];norm=norm[ok];w=(conf*incidence)[ok]
        if not len(v):continue
        tree=cKDTree(v);_,ii=tree.query(p,k=min(64,len(v)),distance_upper_bound=2.5*h,workers=4)
        if ii.ndim==1:ii=ii[:,None]
        for j,row in enumerate(ii):
            sel=row[row<len(v)];
            if not len(sel):continue
            sim=norm[sel]@n[j].T
            # Require alignment with the intended plane and separation from the other.
            for k in range(2):
                vsel=sel[(sim[:,k]>=.866)&(sim[:,k]-sim[:,1-k]>=.12)]
                if len(vsel)>=3:groups[j][k].append((f.view_id,v[vsel]@n[j,k],w[vsel]))
        print('SUPPORT_VIEW',idx+1,len(files),flush=True)
    anchors=[a for pp,nn,cc,g in zip(p,n,c,groups) if (a:=fit_anchor(pp,nn,cc,g,h)) is not None]
    return anchors,{'feature_candidates':len(p),'accepted_anchors':len(anchors),'views':len(seen)}


def correct(vertices,faces,anchors,h,regularization=.25,max_step_voxels=.5):
    v=np.asarray(vertices,float);f=np.asarray(faces,np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid mesh')
    if h<=0 or regularization<=0 or not 0<max_step_voxels<=1:raise ValueError('Invalid parameters')
    if not anchors:return v.copy(),f.copy(),{'anchors':0,'moved_vertices':0,'connectivity_preserved':True,'status':'no_supported_features'}
    # Permanent topology: vertices/face indices do not change. Protect open/nonmanifold edges.
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);ed,cnt=np.unique(edges,axis=0,return_counts=True)
    protected=np.zeros(len(v),bool);protected[ed[cnt!=2].ravel()]=True
    incident=[[] for _ in v]
    for i,tri in enumerate(f):
        for j in tri:incident[j].append(i)
    tri=v[f];base_cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);base_area=np.linalg.norm(base_cross,axis=1);base_n=unit(base_cross)
    points=np.array([a.point for a in anchors]);tree=cKDTree(points);near,ids=tree.query(v,k=1,distance_upper_bound=1.25*h,workers=4)
    out=v.copy();reasons=Counter();proposals=[]
    for j in np.flatnonzero(np.isfinite(near)):
        if protected[j] or not incident[j]:reasons['boundary_or_nonmanifold_protected']+=1;continue
        a=anchors[ids[j]];N=a.normals;idx=np.asarray(incident[j]);n=base_n[idx]
        # Do not pull flat patches toward a ridge. Both local normal modes must exist.
        sim=np.abs(n@N.T)
        if not ((sim[:,0]>.70)&(sim[:,0]-sim[:,1]>.10)).any() or not ((sim[:,1]>.70)&(sim[:,1]-sim[:,0]>.10)).any():reasons['not_a_two_sided_ridge']+=1;continue
        r=N@v[j]-a.offsets
        try:delta=-np.linalg.solve(N.T@N+regularization*np.eye(3),N.T@r)
        except np.linalg.LinAlgError:reasons['ill_conditioned']+=1;continue
        length=np.linalg.norm(delta)
        if length<1e-10:continue
        w=a.confidence*max(0,1-(near[j]/(1.25*h))**2)
        delta*=w*min(1,max_step_voxels*h/length)
        if np.linalg.norm(N@(v[j]+delta)-a.offsets)>=np.linalg.norm(r):reasons['no_plane_residual_improvement']+=1;continue
        proposals.append((a.confidence,j,delta,idx))
    # Deterministic local transactions; re-evaluate incident faces after neighboring moves.
    for _,j,delta,idx in sorted(proposals,key=lambda x:(-x[0],x[1])):
        before=out[j].copy();accepted=False
        for step in (1.,.5,.25,.125):
            out[j]=v[j]+step*delta;pts=out[f[idx]];cr=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]);length=np.linalg.norm(cr,axis=1)
            ok=(base_area[idx]>1e-14)&(length>=.50*base_area[idx])&(length<=2*base_area[idx])&(np.sum(unit(cr)*base_n[idx],axis=1)>.5)
            if ok.all():accepted=True;break
        if not accepted:out[j]=before;reasons['local_face_quality_veto']+=1
    move=np.linalg.norm(out-v,axis=1);changed=move>1e-12
    return out,f.copy(),{'anchors':len(anchors),'candidate_vertices':len(proposals),'moved_vertices':int(changed.sum()),'moved_fraction':float(changed.mean()),'max_displacement':float(move.max()),'max_displacement_in_voxels':float(move.max()/h),'connectivity_preserved':True,'rejected':dict(reasons),'self_intersections_checked':False,'status':'experimental_geometry_only'}
