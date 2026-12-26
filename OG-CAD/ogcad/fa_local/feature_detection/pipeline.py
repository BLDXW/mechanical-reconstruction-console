from __future__ import annotations
"""Multi-scale VCM + robust two-sided fitting; no extra neural model."""
from dataclasses import dataclass,asdict
from enum import IntEnum
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from .vcm import vcm_integrals,cgal_integrals,convolve
from .fitting import robust_plane,angle_variance,quadratic_curvature,log_slope

class Label(IntEnum):
    UNCERTAIN=0
    HARD_EDGE=1
    SMOOTH_BLEND=2
    CHAMFER_FACE=3
    SMOOTH_SURFACE=4
    CORNER_JUNCTION=5

@dataclass
class FeatureConfig:
    spacing: float | None = None
    offset_radius: float | None = None
    convolution_factors: tuple = (2.5,3.5,5.)
    reach_bound: float | None = None
    samples: int = 4096
    seed: int = 7
    min_neighbors: int = 18
    min_side_points: int = 6
    min_views: int = 2
    reference_views: int = 3
    min_angle_degrees: float = 25.
    edge_threshold: float = .55
    beta_tolerance: float = .9
    gamma_tolerance: float = .65
    max_fit_relative: float = .12
    max_points: int = 12000
    backend: str = 'sobol'
    cgal_executable: str | None = None

    def __post_init__(self):
        for name in ('spacing','offset_radius','reach_bound'):
            val=getattr(self,name)
            if val is not None and (not np.isfinite(val) or val<=0):raise ValueError(f'{name} must be positive')
        r=np.asarray(self.convolution_factors,float)
        if len(r)<3 or not np.isfinite(r).all() or np.any(r<=0) or np.any(np.diff(r)<=0):raise ValueError('at least three increasing positive scales required')
        if self.samples<256 or self.samples&(self.samples-1):raise ValueError('samples must be a power of two >=256')
        if self.backend not in ('sobol','cgal'):raise ValueError('backend must be sobol or cgal')
        if self.backend=='cgal' and not self.cgal_executable:raise ValueError('provide cgal_executable')
        for key in ('min_neighbors','min_side_points','min_views','reference_views','max_points'):
            if getattr(self,key)<1:raise ValueError(f'{key} must be positive')
        if not 0<self.edge_threshold<=1 or not 0<self.min_angle_degrees<90:raise ValueError('invalid confidence/angle threshold')

@dataclass
class Observations:
    points: np.ndarray
    normals: np.ndarray
    confidence: np.ndarray
    covariance: np.ndarray
    view_count: np.ndarray
    oriented: bool = False
    view_groups: list | None = None
    sampling: dict | None = None  # provenance for adaptive acquisition

    def __post_init__(self):
        for name in ('points','normals','confidence','covariance','view_count'):setattr(self,name,np.asarray(getattr(self,name)))
        n=len(self.points)
        if self.points.shape!=(n,3) or self.normals.shape!=(n,3) or self.confidence.shape!=(n,) or self.covariance.shape!=(n,3,3) or self.view_count.shape!=(n,):raise ValueError('invalid observation array shapes')
        for name in ('points','normals','confidence','covariance','view_count'):
            if not np.isfinite(getattr(self,name)).all():raise ValueError(f'nonfinite {name}')
        length=np.linalg.norm(self.normals,axis=1)
        if np.any(length<1e-10):raise ValueError('zero normals are not valid feature observations')
        self.normals=self.normals/length[:,None]
        if np.any((self.confidence<0)|(self.confidence>1)) or np.any(self.view_count<1):raise ValueError('invalid confidence/view count')
        if not np.allclose(self.covariance,self.covariance.transpose(0,2,1),atol=1e-10) or np.min(np.linalg.eigvalsh(self.covariance)) < -1e-10:raise ValueError('covariance must be positive semidefinite')
        if len(np.unique(self.points,axis=0))!=n:raise ValueError('observation points must be distinct; aggregate duplicated sites')
        if self.view_groups is not None:
            if len(self.view_groups)!=n:raise ValueError('view_groups length must match sites')
            self.view_groups=[tuple(sorted(set(map(str,g)))) for g in self.view_groups]
            if any(len(g)!=self.view_count[i] for i,g in enumerate(self.view_groups)):raise ValueError('view_count must equal unique view_groups size')

@dataclass
class FeatureResult:
    points: np.ndarray
    confidence: np.ndarray
    blend_confidence: np.ndarray
    tangent: np.ndarray
    normal_plus: np.ndarray
    normal_minus: np.ndarray
    theta: np.ndarray
    theta_variance: np.ndarray
    labels: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    curvature: np.ndarray
    radii: np.ndarray
    vcm_score: np.ndarray
    normal_angles: np.ndarray
    evidence: np.ndarray
    valid_scales: np.ndarray
    metadata: dict

    def save(self,path):
        fields={k:v for k,v in self.__dict__.items() if k!='metadata'}
        np.savez_compressed(path,metadata=json.dumps(self.metadata),**fields)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            return cls(**{k:d[k] for k in cls.__dataclass_fields__ if k!='metadata'},metadata=json.loads(str(d['metadata'].item())))

    def summary(self):
        return dict(points=len(self.points),labels={x.name:int((self.labels==x.value).sum()) for x in Label},metadata=self.metadata)


class _FeatureBudgetExceeded(MemoryError):
    pass


def collect_frames(frames,spacing,stride=2,max_points=12000,*,adaptive=True):
    """Bound VCM work by adapting its spatial grid, never by dropping
    arbitrary points or downsampling the TSDF input. Keep view IDs and
    separated normal modes, and record the effective feature spacing.
    """
    if not np.isfinite(spacing) or spacing<=0 or type(stride) is not int or stride<1:
        raise ValueError('positive spacing and integer stride required')
    if type(max_points) is not int or max_points<20:
        raise ValueError('max_points must be an integer >=20')
    frames=list(frames)
    if len({f.view_id for f in frames})!=len(frames):raise ValueError('duplicate view_id')
    requested=float(spacing)
    for attempt in range(17):
        try:
            obs=_collect_at_spacing(frames,spacing,stride,max_points)
        except _FeatureBudgetExceeded:
            if not adaptive:raise
            # Re-aggregate from original points, not from the coarser centers.
            spacing*=1.35
            continue
        if len(obs.points)<20:
            raise ValueError('too few valid feature samples at effective spacing; use smaller spacing or higher point budget')
        obs.sampling=dict(requested_spacing=requested,effective_spacing=float(spacing),
                          stride=stride,max_points=max_points,attempts=attempt+1,
                          auto_coarsened=attempt>0,retained_sites=len(obs.points))
        return obs
    raise MemoryError('feature point budget could not be met after 17 grid scales; check scene bounds or increase --max-vcm-points')


def _collect_at_spacing(frames,spacing,stride,max_points):
    groups={}
    total=0
    threshold=np.cos(np.pi/6)
    for frame in frames:
        sl=(slice(None,None,stride),slice(None,None,stride))
        p0=frame.points[sl]; n0=frame.normals[sl]
        c0=frame.confidence[sl]*frame.opacity[sl]
        mask=frame.valid[sl] & (np.linalg.norm(n0,axis=-1)>.5) & (c0>.05)
        p=p0[mask]; n=n0[mask]; c=c0[mask]
        ij=np.floor(p/spacing).astype(np.int64)
        for x,normal,weight,ijk in zip(p,n,c,ij):
            key=tuple(ijk)
            modes=groups.setdefault(key,[])
            chosen=None
            for mode in modes:
                if normal@mode['normal']>threshold:chosen=mode;break
            if chosen is None:
                total+=1
                if total>max_points:
                    raise _FeatureBudgetExceeded('feature point budget exceeded; increase stride or spacing explicitly')
                chosen=dict(normal=normal,center=x.copy(),normal_sum=np.zeros(3),
                            scatter=np.zeros((3,3)),weight=0.,count=0,views=set())
                modes.append(chosen)
            # Weighted online central moments. No stored raw pixel lists;
            # the covariance agrees with the previous two-pass formula.
            old=chosen['weight']
            new=old+weight
            delta=x-chosen['center']
            chosen['center']+=weight/new*delta
            chosen['scatter']+=weight*old/new*np.outer(delta,delta)
            chosen['normal_sum']+=weight*normal
            chosen['weight']=new
            chosen['count']+=1
            chosen['views'].add(frame.view_id)
    points=[]; normals=[]; conf=[]; covariance=[]; counts=[]; view_groups=[]
    for modes in groups.values():
        for mode in modes:
            w=mode['weight']
            points.append(mode['center']);normals.append(mode['normal_sum']/w)
            conf.append(w/mode['count']);covariance.append(mode['scatter']/w)
            counts.append(len(mode['views']));view_groups.append(tuple(sorted(mode['views'])))
    if len(points)<20:raise ValueError('too few valid feature samples')
    points=np.array(points); _,keep=np.unique(points,axis=0,return_index=True)
    return Observations(points[keep],np.array(normals)[keep],np.array(conf)[keep],np.array(covariance)[keep],np.array(counts)[keep],oriented=False,view_groups=[view_groups[i] for i in keep])


def detect(observations,config=None):
    cfg=config or FeatureConfig(); obs=observations; p=obs.points; n=obs.normals; N=len(p)
    if N<20:raise ValueError('at least 20 sites required')
    if N>cfg.max_points:raise MemoryError('feature point budget exceeded')
    tree=cKDTree(p)
    spacing=(obs.sampling['effective_spacing'] if obs.sampling is not None else cfg.spacing) or float(np.median(tree.query(p,k=2)[0][:,1]))
    if spacing<=0:raise ValueError('zero spacing')
    R=cfg.offset_radius or spacing*7
    if cfg.reach_bound is not None:R=min(R,cfg.reach_bound)
    radii=spacing*np.array(cfg.convolution_factors)
    noise=np.sqrt(np.maximum(np.trace(obs.covariance,axis1=1,axis2=2),0)/3)
    if cfg.backend=='cgal':matrices,quad_error,accepted=cgal_integrals(p,R,cfg.cgal_executable)
    else:matrices,quad_error,accepted=vcm_integrals(p,R,cfg.samples,cfg.seed)
    scores,values,vectors,support=convolve(p,matrices,radii,cfg.min_neighbors)
    valid=(support>=cfg.min_neighbors)&(radii[None,:]>=4*noise[:,None])&(radii[None,:]<R)
    K=len(radii); beta=np.full(N,np.nan);gamma=beta.copy();theta=beta.copy();theta_var=beta.copy()
    plus=np.zeros((N,3));minus=plus.copy();tangent=vectors[:,-1,:,2].copy()
    angles=np.full((N,K),np.nan);line=np.zeros(N);fitquality=np.zeros(N);curvature=np.full((N,2),np.nan)
    local_support=np.zeros(N);normal_rank=np.zeros(N);fit_ok=np.zeros((N,K),bool); evidence=np.zeros((N,6));beta_residual=np.full(N,np.inf)
    # Fixed dimensionless gates are initial engineering defaults, not calibrated probabilities.
    min_angle=np.deg2rad(cfg.min_angle_degrees)
    for i in range(N):
        beta[i],beta_residual[i]=log_slope(radii,scores[i],valid[i])
        mid=values[i,-1,1]
        line[i]=(mid-values[i,-1,2])/max(mid,np.finfo(float).tiny)
        fits=[]
        for k,r in enumerate(radii):
            if not valid[i,k]:continue
            ids=np.array(tree.query_ball_point(p[i],r),dtype=int)
            cross=vectors[i,k,:,1]
            signed=(p[ids]-p[i])@cross
            # The sign of e2 is arbitrary; swapping sides does not change the angle.
            pos=ids[signed>spacing*.1];neg=ids[signed<-spacing*.1]
            if min(len(pos),len(neg))<cfg.min_side_points:continue
            sigma=max(noise[i],spacing*.05)
            a=robust_plane(p[pos],n[pos],obs.confidence[pos],p[i],r,sigma)
            b=robust_plane(p[neg],n[neg],obs.confidence[neg],p[i],r,sigma)
            if not a.valid or not b.valid:continue
            # Unsigned mode is explicit: do not invent a convex/concave orientation.
            if not obs.oriented and a.normal@b.normal<0:b.normal=-b.normal
            angles[i,k]=np.arccos(np.clip(a.normal@b.normal,-1,1))
            fit_ok[i,k]=max(a.rms,b.rms)<cfg.max_fit_relative*r
            fits.append((k,a,b))
        if fits:
            validfits=[x for x in fits if fit_ok[i,x[0]]]
            if validfits:
                k,a,b=validfits[0]  # finest supported side normals, not averaged normals
                plus[i]=a.normal;minus[i]=b.normal;theta[i]=angles[i,k]
                theta_var[i]=angle_variance(a,b);fitquality[i]=np.sqrt(a.quality*b.quality)
            gamma[i],_=log_slope(radii,angles[i],valid[i]&fit_ok[i])
        ids=np.array(tree.query_ball_point(p[i],radii[0]),int)
        same=np.abs(n[ids]@n[i])>.9
        if same.sum()>=12:
            curvature[i],_=quadratic_curvature(p[ids[same]],n[i],p[i],obs.confidence[ids[same]],radii[0])
        # C_V, C_P, C_N, C_F, C_O, C_L (last one updated after tangents are known).
        S=np.median(scores[i,valid[i]]) if valid[i].any() else 0.
        T=(min_angle-np.sin(min_angle))/(2*min_angle)
        evidence[i,0]=expit((S-T)/max(T*.35,.004))
        evidence[i,1]=np.exp(-.5*(beta[i]/cfg.beta_tolerance)**2) if np.isfinite(beta[i]) else 0.
        evidence[i,2]=expit((theta[i]-min_angle)/max(np.sqrt(theta_var[i]),np.deg2rad(3))) if np.isfinite(theta_var[i]) else 0.
        evidence[i,3]=fitquality[i]
        localviews=len(set().union(*(obs.view_groups[j] for j in ids))) if obs.view_groups is not None else float(np.median(obs.view_count[ids]))
        local_support[i]=localviews
        tensor=(n[ids]*obs.confidence[ids,None]).T@n[ids]
        normal_rank[i]=np.linalg.eigvalsh(tensor)[0]/max(np.trace(tensor),1e-12)
        evidence[i,4]=min(1,localviews/cfg.reference_views)*float(obs.confidence[ids].mean())
    candidate=(np.nanmedian(scores,axis=1)>.01)&(line>.45)
    for i in range(N):
        ids=np.array(tree.query_ball_point(p[i],radii[-1]),int)
        ids=ids[candidate[ids] & (np.arange(N)[ids]!=i)]
        if len(ids):evidence[i,5]=np.average(np.abs(tangent[ids]@tangent[i]),weights=np.maximum(obs.confidence[ids],1e-12))
    weights=np.array([1,1.5,1.5,1,1,1.])
    confidence=np.exp((np.log(np.maximum(evidence,1e-30))*weights).sum(1)/weights.sum())
    # These hard validity gates cannot be overridden by the geometric mean.
    enough=valid.sum(1)>=3
    good_quad=np.ones(N,bool) if cfg.backend=='cgal' else (accepted>=16)&(quad_error<1.)
    fit_scales=(valid&fit_ok).sum(1)>=3
    hard=enough&fit_scales&good_quad&(local_support>=cfg.min_views)&(line>.45)&(confidence>=cfg.edge_threshold)&(theta>min_angle)&(np.abs(beta)<cfg.beta_tolerance)&(np.abs(gamma)<cfg.gamma_tolerance)&(beta_residual<.5)
    labels=np.full(N,Label.UNCERTAIN,dtype=np.int16)
    # Smooth normals with low jump may be classified without requiring log(0) slopes.
    lowjump=np.nan_to_num(theta,nan=np.inf)<min_angle*.6
    smooth=enough&good_quad&(local_support>=cfg.min_views)&(lowjump|((np.abs(beta-2)<1.)&(np.abs(gamma-1)<.7)))
    labels[smooth]=Label.SMOOTH_SURFACE
    corner=enough&good_quad&(normal_rank>.04)&(np.abs(beta)<cfg.beta_tolerance)&(values[:,-1,2]/np.maximum(values[:,-1,1],1e-30)>.45)&(np.median(scores,axis=1)>.10)&(local_support>=cfg.min_views)
    labels[corner]=Label.CORNER_JUNCTION
    labels[hard]=Label.HARD_EDGE
    confidence[~(enough&fit_scales&good_quad&(local_support>=cfg.min_views))]=0  # preserve continuous candidate scores; field also gates by HARD_EDGE label
    blend=np.zeros(N)
    # A cylinder alone is not a fillet. Require nearby flat support AND a curved,
    # radius-consistent smooth neighborhood before calling it a smooth blend.
    flat=np.isfinite(curvature[:,0])&(np.abs(curvature[:,0])*spacing<.025)&smooth
    curved=np.isfinite(curvature[:,0])&(np.abs(curvature[:,0])*spacing>.04)&smooth
    for i in np.flatnonzero(curved):
        ids=np.array(tree.query_ball_point(p[i],radii[-1]*2),int)
        curved_ids=ids[curved[ids]];flat_ids=ids[flat[ids]]
        if len(curved_ids)<8 or len(flat_ids)<6:continue
        k=np.abs(curvature[curved_ids,0]);radius=1/np.maximum(k,1e-12)
        stability=np.std(radius)/max(np.mean(radius),1e-12)
        if stability<.35 and np.isfinite(beta[i]) and abs(beta[i]-2)<1. and np.isfinite(gamma[i]) and abs(gamma[i]-1)<.7:
            labels[i]=Label.SMOOTH_BLEND;blend[i]=float(np.exp(-stability)*obs.confidence[i])
    # Conservative planar strip recognition between two supported, parallel hard edges.
    _mark_chamfers(p,n,tree,labels,curvature,confidence,tangent,plus,minus,spacing,radii)
    tangent[labels==Label.CORNER_JUNCTION]=0  # junctions have no unique line tangent
    return FeatureResult(p.copy(),confidence,blend,tangent,plus,minus,theta,theta_var,labels,beta,gamma,curvature,radii,scores,angles,evidence,valid,
        dict(config=asdict(cfg),sampling=obs.sampling,spacing=spacing,offset_radius=R,normal_orientation='outward_supplied' if obs.oriented else 'unsigned_local',
             reach_status='user_supplied_bound' if cfg.reach_bound is not None else 'unverified_scale_assumption',
             vcm_backend=cfg.backend,quadrature_samples=cfg.samples if cfg.backend=='sobol' else None,
             quadrature_relative_error_median=float(np.nanmedian(quad_error)) if cfg.backend=='sobol' else None,
             evidence_columns=['VCM','persistence','normal_jump','fit_quality','observation','line_continuity'],
             confidence_interpretation='uncalibrated_score',classification='conservative_local_geometry; unresolved regions remain UNCERTAIN'))


def _mark_chamfers(p,n,tree,labels,curvature,confidence,tangent,plus,minus,spacing,radii):
    flat=(labels==Label.SMOOTH_SURFACE)&np.isfinite(curvature[:,0])&(np.abs(curvature[:,0])*spacing<.025)
    seen=np.zeros(len(p),bool);edges=np.flatnonzero(labels==Label.HARD_EDGE)
    if len(edges)<12:return
    edge_tree=cKDTree(p[edges])
    for start in np.flatnonzero(flat):
        if seen[start]:continue
        component=[];stack=[start];seen[start]=True
        while stack:
            i=stack.pop();component.append(i)
            for j in tree.query_ball_point(p[i],spacing*2.1):
                if flat[j] and not seen[j] and abs(n[j]@n[start])>.98:seen[j]=True;stack.append(j)
        if len(component)<12:continue
        ids=np.array(component,int);center=p[ids].mean(0)
        near=np.unique(np.concatenate([edge_tree.query_ball_point(x,radii[0]) for x in p[ids]]))
        if len(near)<12:continue
        e=edges[near.astype(int)]; t=tangent[e[0]]
        e=e[np.abs(tangent[e]@t)>.9]
        if len(e)<12:continue
        side=np.cross(n[start],t);length=np.linalg.norm(side)
        if length<.2:continue
        side/=length;projection=(p[e]-center)@side
        left=e[projection<-spacing];right=e[projection>spacing]
        if min(len(left),len(right))<6:continue
        width=abs(np.median((p[right]-center)@side)-np.median((p[left]-center)@side))
        extent=np.ptp((p[ids]-center)@t)
        if width<3*spacing or width>extent*.65:continue
        # Both boundaries must each have the middle plane as one side and an
        # outer normal on opposite transverse directions. This rejects a slab strip.
        outer=[]
        for group in (left,right):
            a=np.median(plus[group],axis=0);b=np.median(minus[group],axis=0)
            if max(abs(a@n[start]),abs(b@n[start]))<.9:break
            outer.append(b if abs(a@n[start])>abs(b@n[start]) else a)
        if len(outer)!=2 or (outer[0]@side)*(outer[1]@side)>=0:continue
        labels[ids]=Label.CHAMFER_FACE
