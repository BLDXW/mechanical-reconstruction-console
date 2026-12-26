"""One-sided IRLS plane fits, normal uncertainty and local quadratic curvature."""
from dataclasses import dataclass
import numpy as np

@dataclass
class PlaneFit:
    normal: np.ndarray
    center: np.ndarray
    rms: float
    covariance: np.ndarray
    quality: float
    valid: bool


def robust_plane(points,normals,confidence,center,scale,noise,iterations=10):
    if len(points)<6:
        return PlaneFit(np.zeros(3),np.zeros(3),np.inf,np.zeros((3,3)),0.,False)
    spatial=np.exp(-np.sum((points-center)**2,axis=1)/(2*scale**2))
    # Select a supported normal mode as seed; never average the two sides together.
    similarity=np.abs(normals@normals.T)
    seed=normals[np.argmax((similarity>.9)@confidence)]
    angular=np.exp(-(1-np.abs(normals@seed))/.1)
    base=spatial*angular*confidence
    n=seed.copy(); c=np.average(points,axis=0,weights=np.maximum(base,1e-15)); w=base.copy()
    eig=None
    for _ in range(iterations):
        if w.sum()<1e-12: break
        c=np.average(points,axis=0,weights=w); X=points-c
        cov=(X*w[:,None]).T@X/w.sum()
        eig,U=np.linalg.eigh(cov)
        new=U[:,0]
        if new@seed<0:new=-new
        residual=X@new
        robust_scale=max(1.4826*np.median(np.abs(residual-np.median(residual))),noise,scale*1e-5)
        huber=np.minimum(1.,1.345*robust_scale/np.maximum(np.abs(residual),1e-15))
        w=base*huber
        change=np.linalg.norm(new-n); n=new
        if change<1e-7:break
    if eig is None or eig[1] < scale**2*1e-7:
        return PlaneFit(n,c,np.inf,np.zeros((3,3)),0.,False)
    residual=(points-c)@n; rms=np.sqrt(np.average(residual**2,weights=np.maximum(w,1e-15)))
    effective=w.sum()**2/max(np.sum(w*w),1e-15)
    vals,U=np.linalg.eigh(((points-c)*w[:,None]).T@(points-c)/max(w.sum(),1e-15))
    tangent=U[:,1:]
    variance=max(rms**2,noise**2)/max(effective,1.)
    ncov=(tangent*(variance/np.maximum(vals[1:],scale**2*1e-10)))@tangent.T
    quality=float(np.exp(-rms**2/(2*max(noise,scale*.04)**2)))
    return PlaneFit(n,c,float(rms),ncov,quality,True)


def angle_variance(a,b):
    cosine=np.clip(a.normal@b.normal,-1,1)
    numerator=b.normal@a.covariance@b.normal+a.normal@b.covariance@a.normal
    # Near-parallel / anti-parallel delta method is singular: return conservative tangent variance.
    if 1-cosine*cosine<1e-5:return float(np.trace(a.covariance+b.covariance))
    return float(max(0,numerator/(1-cosine*cosine)))


def quadratic_curvature(points,normal,center,weights,scale):
    if len(points)<12:return np.full(2,np.nan),np.inf
    axis=np.eye(3)[np.argmin(np.abs(normal))]
    u=np.cross(normal,axis); u/=np.linalg.norm(u); v=np.cross(normal,u)
    X=points-center; x=X@u/scale; y=X@v/scale; z=X@normal/scale
    design=np.stack([np.ones(len(x)),x,y,.5*x*x,x*y,.5*y*y],axis=1)
    w=np.maximum(weights,0)*np.exp(-.5*(x*x+y*y))
    if (w>1e-8).sum()<8:return np.full(2,np.nan),np.inf
    a=design*np.sqrt(w[:,None]); b=z*np.sqrt(w)
    coefficients,_,rank,_=np.linalg.lstsq(a,b,rcond=None)
    if rank<6:return np.full(2,np.nan),np.inf
    # Principal curvatures from first and second fundamental forms of a Monge patch.
    fx,fy=coefficients[1:3]; I=np.array([[1+fx*fx,fx*fy],[fx*fy,1+fy*fy]])
    II=np.array([[coefficients[3],coefficients[4]],[coefficients[4],coefficients[5]]])/(scale*np.sqrt(1+fx*fx+fy*fy))
    principal=np.linalg.eigvals(np.linalg.solve(I,II)).real
    principal=principal[np.argsort(np.abs(principal))[::-1]]
    residual=float(np.sqrt(np.average((design@coefficients-z)**2,weights=w))*scale)
    return principal,residual


def log_slope(radii,values,valid):
    good=valid&np.isfinite(values)&(values>1e-8)
    if good.sum()<3:return np.nan,np.inf
    x=np.log(radii[good]); y=np.log(values[good]); x=x-x.mean()
    if np.sum(x*x)<1e-12:return np.nan,np.inf
    slope=float(x@y/(x@x)); residual=float(np.sqrt(np.mean((y-y.mean()-slope*x)**2)))
    return slope,residual
