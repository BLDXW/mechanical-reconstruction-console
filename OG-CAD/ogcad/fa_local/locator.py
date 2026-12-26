"""Two-scale, sign-invariant, view-balanced feature localization.
All coarse moves apply to proposal centers, never to mesh vertices.
"""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from .candidates import observation_arrays
from .geometry import unit, median_weighted, Anchor

@dataclass
class ViewSupport:
    view: str
    camera: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray


def spatial_sample(points,center,weights,step,cap):
    if not len(points):return np.array([],int)
    # One strong sample per small cell, then take nearest distinct cells.
    order=np.argsort(-weights,kind='stable');_,is_=np.unique(np.floor(points[order]/step).astype(np.int64),axis=0,return_index=True);ids=order[is_]
    if len(ids)>cap:ids=ids[np.argsort(np.linalg.norm(points[ids]-center,axis=1),kind='stable')[:cap]]
    return ids


def independent(groups,center,angle_deg=4):
    if len(groups)<2:return False
    dirs=unit(np.array([g.camera for g in groups])-center)
    return bool(np.min(dirs@dirs.T)<np.cos(np.deg2rad(angle_deg)))


def collect(paths,P,N,radii,h,*,fine=False):
    from .frame import Frame
    # Per candidate, two lists of bounded per-view surface groups and compact
    # raw neighborhood. At most 48 points / side / view; 64 raw / view.
    groups=[[[],[]] for _ in P];raw=[[] for _ in P] if fine else None;seen=set()
    if not len(P):return groups,raw,None,None
    for vi,path in enumerate(paths):
        f=Frame.load(path,vi)
        if f.view_id in seen:raise ValueError('Duplicate view ID')
        seen.add(f.view_id);p,n,w,ok=observation_arrays(f);p=p[ok];n=n[ok];w=w[ok]
        if not len(p):continue
        tree=cKDTree(p);cam=f.c2w[:3,3].copy()
        for start in range(0,len(P),32):
            stop=min(start+32,len(P));idslist=tree.query_ball_point(P[start:stop],radii[start:stop],workers=1)
            for j,ids0 in zip(range(start,stop),idslist):
                ids=np.asarray(ids0,int)
                if len(ids)<3:continue
                # abs is for geometric plane membership ONLY; incidence was
                # checked with oriented per-view normals in observation_arrays.
                A=N[j];sim=np.abs(n[ids]@A.T);gap=.30*max(1-abs(float(A[0]@A[1])),.01)
                for k in range(2):
                    mask=(sim[:,k]>=.866)&(sim[:,k]-sim[:,1-k]>=gap)
                    sel=ids[mask]
                    if len(sel)>=3:
                        take=spatial_sample(p[sel],P[j],w[sel],.18*h,48);sel=sel[take]
                        if len(sel)>=3:groups[j][k].append(ViewSupport(f.view_id,cam,p[sel].astype(np.float32),n[sel].astype(np.float32),w[sel].astype(np.float32)))
                if fine:
                    take=spatial_sample(p[ids],P[j],w[ids],.20*h,64);sel=ids[take]
                    if len(sel)>=6:raw[j].append(ViewSupport(f.view_id,cam,p[sel].astype(np.float32),n[sel].astype(np.float32),w[sel].astype(np.float32)))
        if vi%7==0:print('FINE_VIEW' if fine else 'COARSE_VIEW',vi+1,len(paths),flush=True)
    return groups,raw,None,None


def flatten(groups):
    X=np.concatenate([g.points for g in groups]).astype(float);w=np.concatenate([g.weights/max(g.weights.sum(),1e-12) for g in groups]).astype(float);return X,w


def plane(groups,seed,center,h,tol,require_independent=True):
    """Robust plane fitting with equal view mass and angular seed trust gate."""
    if len(groups)<2 and require_independent:return None,'insufficient_side_views'
    if not len(groups) or (require_independent and not independent(groups,center)):return None,'insufficient_camera_baseline'
    X,w=flatten(groups)
    if len(X)<6:return None,'insufficient_side_points'
    seed=unit(seed);seed=seed if seed[np.argmax(np.abs(seed))]>=0 else -seed
    ww=w.copy();n=seed.copy()
    for _ in range(6):
        c=np.average(X,axis=0,weights=ww);D=X-c;ev,U=np.linalg.eigh((D*ww[:,None]).T@D/ww.sum());n=U[:,0]
        if n@seed<0:n=-n
        if abs(n@seed)<.866:return None,'axis_refit_changed_too_much'
        if ev[1]<(.06*h)**2:return None,'side_span_degenerate'
        residual=(X-c)@n; scale=max(1.4826*np.median(np.abs(residual-np.median(residual))),.04*h)
        ww=w*np.minimum(1,1.345*scale/np.maximum(np.abs(residual),1e-12))
        if ww.sum()<1e-12:return None,'fit_degenerate'
    med=[];inlier_groups=[]
    for g in groups:
        offsets=g.points@n;m=median_weighted(offsets,g.weights);mad=median_weighted(np.abs(offsets-m),g.weights)
        if mad<=tol:med.append(m);inlier_groups.append(g)
    if not med:return None,'within_view_plane_inconsistent'
    vals=np.asarray(med); keep=np.abs(vals-np.median(vals))<=tol
    accepted=[g for k,g in zip(keep,inlier_groups) if k]
    if (keep.sum()<2 or len(accepted)<2 or not independent(accepted,center)) and require_independent:return None,'cross_view_plane_inconsistent'
    if not keep.any() or keep.sum()<len(groups)*.60:return None,'cross_view_plane_inconsistent'
    b=float(np.median(vals[keep]));r=np.abs(X@n-b)
    return (n,b,accepted,float(np.sqrt(np.average(np.minimum(r,3*tol)**2,weights=w)))),'ok'


def intersection(p,N,b):
    M=N@N.T
    if not np.isfinite(M).all() or np.linalg.eigvalsh(M)[0]<1-np.cos(np.deg2rad(25)):return None
    return p+N.T@np.linalg.solve(M,b-N@p)


def fit_pair(p,N,groups,h,tol,shift):
    fits=[]
    for k in range(2):
        fit,reason=plane(groups[k],N[k],p,h,tol)
        if fit is None:return None,reason
        fits.append(fit)
    A=np.array([a[0] for a in fits]); b=np.array([a[1] for a in fits]);q=intersection(p,A,b)
    if q is None:return None,'ill_conditioned_intersection'
    if np.linalg.norm(q-p)>shift:return None,'extrapolation_too_far'
    return (q,A,b,fits),'ok'


def quadratic_predict(train,test,center,h):
    X,w=flatten(train);Y,_=flatten(test); C=np.average(X,axis=0,weights=w); D=(X-C)/h
    _,U=np.linalg.eigh((D*w[:,None]).T@D/w.sum());normal=U[:,0];basis=U[:,1:];uv=D@basis;zz=D@normal
    def design(uv):
        x,y=uv.T;return np.c_[np.ones(len(x)),x,y,.5*x*x,x*y,.5*y*y]
    A=design(uv);W=np.sqrt(w);a=A*W[:,None];b=zz*W
    coef,_,rank,_=np.linalg.lstsq(a,b,rcond=None)
    if rank<6:return None
    dt=(Y-C)/h;uvt=dt@basis;delta=dt@normal-design(uvt)@coef;x,y=uvt.T
    gx=coef[1]+coef[3]*x+coef[4]*y;gy=coef[2]+coef[4]*x+coef[5]*y
    return np.abs(delta)*h/np.sqrt(1+gx*gx+gy*gy)


def model_preference(raw,sidegroups,N,p,h):
    """Two-fold held-out view comparison, using *all* valid local samples.
    Each fold fits exclusively to training views. Scores are diagnostic, not
    likelihoods; reject when there is insufficient data to compare models.
    """
    ids=sorted({g.view for g in raw}); out=[]
    if len(ids)<4:return None
    # Alternate sorted IDs; try a rotation only to obtain a valid split, not
    # to pick the lowest residual. Exactly one deterministic admissible split.
    for shift in range(min(len(ids),4)):
        ordered=ids[shift:]+ids[:shift]; splits=[set(ordered[::2]),set(ordered[1::2])];valid=True;out=[]
        for trainids,testids in [(splits[0],splits[1]),(splits[1],splits[0])]:
            train=[g for g in raw if g.view in trainids];test=[g for g in raw if g.view in testids]
            if min(len(train),len(test))<2:valid=False;break
            fits=[]
            for k in range(2):
                sg=[g for g in sidegroups[k] if g.view in trainids];sgtest=[g for g in sidegroups[k] if g.view in testids]
                if not sg or not sgtest:valid=False;break
                fit,_=plane(sg,N[k],p,h,.35*h,require_independent=False)
                if fit is None:valid=False;break
                fits.append(fit)
            if not valid:break
            d=quadratic_predict(train,test,p,h)
            if d is None:valid=False;break
            X,w=flatten(test);A=np.array([x[0] for x in fits]);b=np.array([x[1] for x in fits]);r=np.min(np.abs(X@A.T-b),axis=1)
            # Compare per-view equal-mass robust capped RMSE on unseen views.
            rm=lambda x:float(np.sqrt(np.average(np.minimum(x,h)**2,weights=w)))
            out.append((rm(r),rm(d)))
        if valid and len(out)==2:break
    if not valid or len(out)!=2:return None
    double,smooth=np.mean(out,axis=0);return float(double),float(smooth)


def localize(candidates,paths,v,h,mode='full'):
    rejections=Counter(); report={'input_candidates':len(candidates),'mode':mode};P=np.array([c.point for c in candidates]).reshape(-1,3);N=np.array([c.axes for c in candidates]).reshape(-1,2,3)
    if not len(P):return [],dict(report,rejected={},coarse_accepted=0,fine_accepted=0,accepted_anchors=0)
    S=np.array([c.scale for c in candidates]);mesh=cKDTree(v)
    rad=np.minimum(12*h,np.maximum(2.5*h,1.5*S+2.5*h))
    gs,_,_,_=collect(paths,P,N,rad,h);coarse=[];source=[]
    for i,(p,N0,g) in enumerate(zip(P,N,gs)):
        q,reason=fit_pair(p,N0,g,h,tol=.35*max(h,S[i]),shift=min(8*h,1.5*S[i]+.5*h))
        if q is None:rejections['coarse_'+reason]+=1;continue
        if mesh.query(q[0])[0]>2.5*h:rejections['coarse_no_near_mesh']+=1;continue
        coarse.append(q);source.append(candidates[i])
    del gs;report['coarse_accepted']=len(coarse)
    if not coarse:return [],dict(report,rejected=dict(rejections),fine_accepted=0,accepted_anchors=0)
    P=np.array([a[0] for a in coarse]);N=np.array([a[1] for a in coarse]);gs,raw,_,_=collect(paths,P,N,np.full(len(P),2.5*h),h,fine=True)
    good=[];scores=[];sources=Counter();finecount=0
    for j,(p,N0,g) in enumerate(zip(P,N,gs)):
        fit,reason=fit_pair(p,N0,g,h,tol=.35*h,shift=1.5*h)
        if fit is None:rejections['fine_'+reason]+=1;continue
        q,A,b,fits=fit;finecount+=1
        if mesh.query(q)[0]>1.75*h:rejections['fine_no_near_mesh']+=1;continue
        # Inner evidence about coarse center; if fine displacement is large,
        # independently require actual samples close to the final intersection.
        support=[[],[]];fractions=[]
        for g0 in raw[j]:
            dist=np.linalg.norm(g0.points-q,axis=1); sim=np.abs(g0.normals@A.T); sep=max(1-abs(float(A[0]@A[1])),.01)
            near=dist<=1.25*h
            for k in range(2):
                mask=near&(sim[:,k]>=.866)&(sim[:,k]-sim[:,1-k]>=.30*sep)
                if mask.sum()>=3:support[k].append(g0)
            near=dist<=1.5*h
            if near.sum()>=3:
                mm=sim[near]; bad=(np.abs(mm[:,0]-mm[:,1])<.35*sep)|(mm.max(1)<np.cos(np.deg2rad(25)))
                fractions.append(float(np.average(bad,weights=g0.weights[near])))
        if not all(independent(side,q) for side in support):rejections['no_near_dual_surface_support']+=1;continue
        if len(fractions)<2 or np.median(fractions)>.15:rejections['smooth_or_ambiguous_normals']+=1;continue
        pref=model_preference(raw[j],gs[j],A,q,h)
        if pref is None:rejections['model_validation_insufficient']+=1;continue
        double,smooth=pref
        if not (double+.025*h<smooth and double<.85*smooth):rejections['smooth_model_not_rejected']+=1;continue
        # Confidence is a conservative engineering weight, not calibrated prob.
        confidence=float(np.clip(.60+.30*(1-double/max(smooth,1e-12)),.60,.90))
        good.append(Anchor(q,A,b,confidence,tuple(len(x[2]) for x in fits)));scores.append((double/h,smooth/h));sources[source[j].source]+=1
    report.update(fine_accepted=finecount,accepted_anchors=len(good),accepted_by_source=dict(sources),rejected=dict(rejections),
        heldout_double_rmse_h_median=float(np.median(np.array(scores)[:,0])) if scores else None,heldout_smooth_rmse_h_median=float(np.median(np.array(scores)[:,1])) if scores else None)
    return good,report
