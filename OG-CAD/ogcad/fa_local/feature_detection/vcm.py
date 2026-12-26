"""VCM integral backends. Neither backend substitutes local point PCA for VCM."""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc


def vcm_integrals(points, radius, samples=4096, seed=7):
    """Scrambled Sobol quadrature of integral_{Vor(p) intersect B(p,R)} uu^T du.

    For each p, sample uniformly in its radius-R ball; keep only samples whose
    nearest site is p. This per-cell rejection integral needs no overlapping-ball
    correction (unlike the global-mixture MC algorithm in the original paper).
    Returns matrices, split-half relative error diagnostics and accepted counts.
    The diagnostic is not a rigorous confidence bound.
    """
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or not len(p):
        raise ValueError('points must be a nonempty finite N,3 array')
    if len(np.unique(p,axis=0))!=len(p): raise ValueError('deduplicate identical VCM sites first')
    if not np.isfinite(radius) or radius<=0: raise ValueError('R must be positive')
    if samples<256 or samples&(samples-1): raise ValueError('samples must be a power of two >=256')
    u=qmc.Sobol(3,scramble=True,seed=seed).random_base2(int(np.log2(samples)))
    z=2*u[:,0]-1; phi=2*np.pi*u[:,1]; radial=radius*u[:,2]**(1/3)
    offsets=radial[:,None]*np.stack([np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z],axis=1)
    outer=offsets[:,:,None]*offsets[:,None,:]
    factor=(4*np.pi/3)*radius**3
    tree=cKDTree(p); matrices=np.zeros((len(p),3,3)); errors=np.ones(len(p)); counts=np.zeros(len(p),int)
    # Separate scrambled scrambles would be needed for statistical CIs. Split is diagnostic only.
    for start in range(0,len(p),32):
        sites=p[start:start+32]
        nearest=tree.query((sites[:,None,:]+offsets[None,:,:]).reshape(-1,3))[1].reshape(len(sites),samples)
        keep=nearest==np.arange(start,start+len(sites))[:,None]
        a=np.einsum('ns,sij->nij',keep[:,:samples//2],outer[:samples//2])*factor/(samples//2)
        b=np.einsum('ns,sij->nij',keep[:,samples//2:],outer[samples//2:])*factor/(samples//2)
        m=(a+b)/2
        matrices[start:start+len(sites)]=m
        counts[start:start+len(sites)]=keep.sum(1)
        errors[start:start+len(sites)]=np.linalg.norm(a-b,axis=(1,2))/np.maximum(np.linalg.norm(m,axis=(1,2)),np.finfo(float).tiny)
    return matrices,errors,counts


def cgal_integrals(points,radius,executable):
    """Optional CGAL helper returns un-convolved per-site covariance (r=0)."""
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/'points.xyz'; target=Path(tmp)/'cov.txt'
        np.savetxt(source,points,fmt='%.17g')
        subprocess.run([str(Path(executable).resolve()),str(source),str(target),str(radius)],check=True,capture_output=True,text=True)
        values=np.loadtxt(target,ndmin=2)
    if values.shape!=(len(points),6) or not np.isfinite(values).all(): raise ValueError('invalid CGAL covariance output')
    # CGAL order: xx,xy,xz,yy,yz,zz.
    m=np.empty((len(points),3,3))
    for k,(i,j) in enumerate(((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))): m[:,i,j]=m[:,j,i]=values[:,k]
    return m,np.full(len(points),np.nan),np.full(len(points),-1)


def convolve(points,matrices,radii,min_neighbors):
    tree=cKDTree(points); N=len(points); K=len(radii)
    eigenvalues=np.zeros((N,K,3)); eigenvectors=np.zeros((N,K,3,3)); support=np.zeros((N,K),int)
    for k,r in enumerate(radii):
        for i,point in enumerate(points):
            ids=tree.query_ball_point(point,r)
            support[i,k]=len(ids)
            # Sum, NOT a covariance of surface sample positions or a normalized normal tensor.
            matrix=matrices[ids].sum(0)
            vals,vecs=np.linalg.eigh(matrix)
            eigenvalues[i,k]=np.maximum(vals[::-1],0); eigenvectors[i,k]=vecs[:,::-1]
    trace=eigenvalues.sum(-1)
    score=np.divide(eigenvalues[:,:,1],trace,out=np.zeros_like(trace),where=trace>0)
    return score,eigenvalues,eigenvectors,support
