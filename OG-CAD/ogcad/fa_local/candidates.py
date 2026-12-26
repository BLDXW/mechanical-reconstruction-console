"""Budgeted hybrid proposal generation; proposals are not accepted edges."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .geometry import unit

@dataclass
class Candidate:
    point: np.ndarray
    axes: np.ndarray
    scale: float
    score: float
    source: str


def key(p,step):return tuple(np.floor(np.asarray(p)/step).astype(np.int64))

def vcm_candidates(path,h,weak=True):
    if path is None:return []
    import json
    with np.load(path,allow_pickle=False) as z:
        P=z['points']; axes=unit(np.stack([z['normal_plus'],z['normal_minus']],axis=1)); labels=z['labels']; scores=z['confidence']; meta=json.loads(str(z['metadata'].item()))
        s=float(meta.get('spacing',h)); s=max(s,h)
        E=z['evidence']; theta=np.rad2deg(z['theta']); raw=np.sqrt(np.maximum(E[:,0],0)*np.maximum(E[:,2],0))
        good=np.isfinite(P).all(1)&np.isfinite(axes).all((1,2))&(np.linalg.norm(axes,axis=2).min(1)>.99)&np.isfinite(theta)&(theta>=25)
        hard=good&(labels==1)&(scores>=.45)
        # Soft candidate evidence, not final permission to edit. Explicit known
        # smooth/blend/chamfer labels are not promoted by this branch.
        soft=good&(labels==0)&(raw>=.40)&(E[:,3]>=.30)&(E[:,4]>=.20) if weak else np.zeros(len(P),bool)
        result=[]
        for i in np.flatnonzero(hard|soft):
            result.append(Candidate(P[i],axes[i],s,float(scores[i] if hard[i] else .45*raw[i]),'vcm_hard' if hard[i] else 'vcm_soft'))
        return result


def mesh_candidates(v,f,h,max_pool):
    tri=v[f]; fn=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])); centers=tri.mean(1)
    valid=np.linalg.norm(fn,axis=1)>.9;fn=fn[valid];centers=centers[valid]
    if len(centers)<2:return []
    # Sample spatial representatives rather than favor densely tessellated patches.
    _,rep=np.unique(np.floor(v/(1.5*h)).astype(np.int64),axis=0,return_index=True); p=v[np.sort(rep)]
    tree=cKDTree(centers); _,ii=tree.query(p,k=min(32,len(fn)),distance_upper_bound=3*h,workers=4)
    if ii.ndim==1:ii=ii[:,None]
    modes=[]
    for a,ids in zip(p,ii):
        ids=ids[ids<len(fn)]
        if len(ids)<6:continue
        normals=fn[ids]; tensor=normals.T@normals/len(normals);eig=np.linalg.eigvalsh(tensor)
        if eig[1]<.07 or eig[0]>.16:continue
        # Pick strongly separated supported axes; orientation is not a plane label.
        sim=np.abs(normals@normals.T); counts=(sim>=.92).sum(1); j=np.argmax(counts)
        other=np.flatnonzero((sim[j]<np.cos(np.deg2rad(25)))&(counts>=3))
        if len(other)==0 or counts[j]<3:continue
        k=other[np.argmax(counts[other])];s=float(np.sqrt(max(eig[1],0)))
        modes.append(Candidate(a,np.stack([normals[j],normals[k]]),h,float(min(.85,s+.25)),'mesh'))
    modes.sort(key=lambda x:-x.score);return modes[:max_pool]


def observation_arrays(frame):
    P=frame.points;N=frame.normals;conf=frame.confidence*frame.opacity
    # True view-facing incidence check BEFORE using unoriented plane axes.
    inc=np.sum(N*unit(frame.c2w[:3,3]-P),axis=-1)
    ok=frame.valid&(conf>=.30)&(inc>=.20)&np.isfinite(P).all(-1)&np.isfinite(N).all(-1)
    return P,N,conf*inc,ok


def raw_candidates(paths,h,max_pool):
    from .frame import Frame
    cells={}; step=1.5*h; view_ids=set();overflow=0
    for vi,path in enumerate(paths):
        frame=Frame.load(path,vi)
        if frame.view_id in view_ids:raise ValueError('Duplicate view ID')
        view_ids.add(frame.view_id);P,N,W,ok=observation_arrays(frame)
        for axis in [0,1]:
            sl=[slice(None),slice(None)];sr=sl.copy();sl[axis]=slice(None,-1);sr[axis]=slice(1,None);sl=tuple(sl);sr=tuple(sr)
            q,r=P[sl],P[sr]; a,b=N[sl],N[sr];cos=np.abs(np.einsum('...i,...i->...',a,b));delta=np.linalg.norm(q-r,axis=-1)
            good=ok[sl]&ok[sr]&(cos<np.cos(np.deg2rad(25)))&(delta<=1.6*h)
            if not good.any():continue
            pts=(q[good]+r[good])*.5;axes=np.stack([a[good],b[good]],1);sc=(1-cos[good])*np.sqrt(W[sl][good]*W[sr][good])
            # Each view contributes one representative per cell/axis; sort by score.
            order=np.argsort(-sc,kind='stable');_,keep=np.unique(np.floor(pts[order]/step).astype(np.int64),axis=0,return_index=True)
            for j in order[keep]:
                k=key(pts[j],step); old=cells.get(k)
                if old is None:
                    if len(cells)>=max_pool*8:overflow+=1;continue
                    cells[k]=[float(sc[j]),pts[j].copy(),axes[j].copy(),{frame.view_id}]
                else:
                    old[3].add(frame.view_id)
                    if sc[j]>old[0]:old[:3]=[float(sc[j]),pts[j].copy(),axes[j].copy()]
        if vi%10==0:print('RAW_PROPOSAL_VIEW',vi+1,len(paths),len(cells),flush=True)
    out=[]
    for score,p,N,views in cells.values():
        if len(views)>=2:out.append(Candidate(p,N,h,float(min(.95,.35+.65*score)), 'raw'))
    out.sort(key=lambda c:-c.score)
    return out[:max_pool],{'raw_cells':len(cells),'raw_multiview_cells':len(out),'raw_pool_overflow':overflow}


def merge_candidates(groups,v,h,budget):
    tree=cKDTree(v); buckets={}; report={}
    # Reserve coverage for each source so a large pool of noisy proposals cannot
    # starve strong VCM features. Final spatial cap is explicit in report.
    priority={'vcm_hard':0,'raw':1,'mesh':2,'vcm_soft':3}
    allc=[c for g in groups for c in g];report['proposed_by_source']={s:sum(c.source==s for c in allc) for s in priority}
    for c in sorted(allc,key=lambda x:(priority[x.source],-x.score)):
        if tree.query(c.point)[0]>min(8*h,1.5*c.scale+1.5*h):continue
        k=key(c.point,1.25*h)
        if k not in buckets:buckets[k]=c
    # Round-robin across sources with fixed priority, spatial bins already deduped.
    lists=[[c for c in buckets.values() if c.source==s] for s in priority];out=[]
    for i in range(max([len(x) for x in lists]+[0])):
        for group in lists:
            if i<len(group) and len(out)<budget:out.append(group[i])
        if len(out)>=budget:break
    report['spatial_candidates']=len(buckets);report['budget_rejected']=max(0,len(buckets)-len(out));report['retained_by_source']={s:sum(c.source==s for c in out) for s in priority}
    return out,report
