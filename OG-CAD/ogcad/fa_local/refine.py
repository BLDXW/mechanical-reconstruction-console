"""FA v0.4.1-local: optional residual refinement of a supplied TSDF mesh."""
from pathlib import Path
import argparse,json,hashlib,time
from collections import Counter
import numpy as np
from .candidates import vcm_candidates,mesh_candidates,raw_candidates,merge_candidates
from .locator import localize,collect
from .geometry import correct,fit_anchor,collect_anchors
VERSION='0.4.1-local'

def read_mesh(path):
    try:
        import trimesh
    except ModuleNotFoundError:
        # Minimal strict fallback for our ASCII synthetic mesh fixture only.
        with open(path,'rb') as f:
            if f.readline().strip()!=b'ply' or f.readline().strip()!=b'format ascii 1.0':raise ValueError('Install trimesh for non-ASCII PLY meshes')
            nv=nf=None;fields=[];face_fields=[];section=None
            while True:
                line=f.readline().decode().strip()
                if line=='end_header':break
                if not line:raise ValueError('Invalid PLY')
                x=line.split()
                if x[0]=='element':section=x[1];nv=int(x[2]) if section=='vertex' else nv;nf=int(x[2]) if section=='face' else nf
                if x[0]=='property' and section=='vertex':fields.append(x[-1])
                if x[0]=='property' and section=='face' and x[1]!='list':face_fields.append(x[-1])
            if nv is None or nf is None:raise ValueError('Missing PLY vertices or faces')
            V=np.loadtxt(f,max_rows=nv,ndmin=2);F=np.loadtxt(f,max_rows=nf,dtype=int,ndmin=2)
            if F.shape[0]!=nf or F.shape[1]<4 or not np.all(F[:,0]==3):raise ValueError('Triangular mesh required')
            v=V[:,[fields.index(k) for k in ('x','y','z')]];f=F[:,1:4]
            rgb=None
            if all(k in fields for k in ('red','green','blue')):rgb=('vertex',V[:,[fields.index(k) for k in ('red','green','blue')]].astype(np.uint8))
            elif all(k in face_fields for k in ('red','green','blue')):rgb=('face',F[:,[4+face_fields.index(k) for k in ('red','green','blue')]].astype(np.uint8))
            return v,f,rgb
    m=trimesh.load(str(path),force='mesh',process=False);c=None
    if getattr(m.visual,'kind',None)=='vertex':c=('vertex',np.asarray(m.visual.vertex_colors).copy())
    elif getattr(m.visual,'kind',None)=='face':c=('face',np.asarray(m.visual.face_colors).copy())
    return np.asarray(m.vertices,float),np.asarray(m.faces,np.int64),c

def write_mesh(path,v,f,c):
    try:import trimesh
    except ModuleNotFoundError:
        with open(path,'w') as fp:
            fp.write(f'ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty double x\nproperty double y\nproperty double z\n')
            if c is not None and c[0]=='vertex':
                for name in ['red','green','blue']:fp.write(f'property uchar {name}\n')
            fp.write(f'element face {len(f)}\nproperty list uchar int vertex_indices\n')
            if c is not None and c[0]=='face':
                for name in ['red','green','blue']:fp.write(f'property uchar {name}\n')
            fp.write('end_header\n')
            if c is None or c[0]!='vertex':np.savetxt(fp,v,fmt='%.17g')
            else:np.savetxt(fp,np.c_[v,c[1][:,:3]],fmt=['%.17g']*3+['%d']*3)
            F=np.c_[np.full(len(f),3),f]
            if c is not None and c[0]=='face':F=np.c_[F,c[1][:,:3]]
            np.savetxt(fp,F,fmt='%d')
        return
    props={} if c is None else {c[0]+'_colors':c[1]}
    trimesh.Trimesh(vertices=v,faces=f,process=False,**props).export(str(path))


def run(mesh,frames,features,h,out,proposal='fused',localizer='coarse_fine',budget=2048):
    st=time.monotonic();out=Path(out);out.mkdir(parents=True,exist_ok=False);v,f,colors=read_mesh(mesh);paths=sorted(Path(frames).glob('*.npz'))
    if h<=0 or budget<1 or not paths or len(v)<3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid inputs')
    if localizer=='legacy':
        if not features:raise ValueError('Legacy localizer requires VCM NPZ')
        anchors,r=collect_anchors(features,frames,h);pr={'mode':'legacy_hard_vcm'}
    else:
        a=vcm_candidates(features,h,weak=proposal=='fused');groups=[a];pr={}
        if proposal=='fused':
            m=mesh_candidates(v,f,h,budget*2);b,raw=raw_candidates(paths,h,budget*2);groups.extend([m,b]);pr.update(raw)
        if proposal=='vcm_hard' and not features:raise ValueError('VCM-only mode requires feature file')
        cand,diag=merge_candidates(groups,v,h,budget);pr.update(diag)
        np.savez_compressed(out/'candidates.npz',points=np.array([c.point for c in cand]).reshape(-1,3),axes=np.array([c.axes for c in cand]).reshape(-1,2,3),scale=np.array([c.scale for c in cand]),source=np.array([c.source for c in cand]),score=np.array([c.score for c in cand]))
        print('CANDIDATES',json.dumps(pr),flush=True)
        if localizer=='unsigned':
            P=np.array([c.point for c in cand]).reshape(-1,3);N=np.array([c.axes for c in cand]).reshape(-1,2,3);gs,_,_,_=collect(paths,P,N,np.full(len(P),2.5*h),h)
            anchors=[];rej=0
            for c,g in zip(cand,gs):
                gg=[[(s.view,s.points@c.axes[k],s.weights) for s in g[k]] for k in range(2)]
                an=fit_anchor(c.point,c.axes,max(.45,c.score),gg,h)
                if an is None:rej+=1
                else:anchors.append(an)
            r=dict(input_candidates=len(cand),accepted_anchors=len(anchors),rejected={'offset_or_support':rej},mode='unsigned_balanced')
        else:anchors,r=localize(cand,paths,v,h)
    print('LOCALIZATION',json.dumps(r),flush=True)
    np.savez_compressed(out/'anchors.npz',points=np.array([a.point for a in anchors]).reshape(-1,3),normals=np.array([a.normals for a in anchors]).reshape(-1,2,3),offsets=np.array([a.offsets for a in anchors]).reshape(-1,2),confidence=np.array([a.confidence for a in anchors]))
    vo,fo,rep=correct(v,f,anchors,h)
    assert np.array_equal(f,fo)
    write_mesh(out/'hybrid_local.ply',vo,fo,colors);vr,fr,cr=read_mesh(out/'hybrid_local.ply')
    if not np.array_equal(fr,f) or not np.allclose(vr,vo,rtol=1e-6,atol=1e-8):raise RuntimeError('Export changed mesh indexing or positions')
    if colors is not None and (cr is None or cr[0]!=colors[0] or not np.array_equal(cr[1][:,:3],colors[1][:,:3])):raise RuntimeError('Output colors differ from original')
    report={'version':VERSION,'source_mesh':str(mesh),'voxel_size':h,'views':len(paths),'proposal':proposal,'proposal_report':pr,'localizer':localizer,'support':r,'correction':rep,'colors_preserved': None if colors is None else colors[0],'seconds':time.monotonic()-st}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2),flush=True);return report
