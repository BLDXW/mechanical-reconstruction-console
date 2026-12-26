from __future__ import annotations
"""Canonical OpenCV camera-z observation format (from FA 0.3.1)."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Frame:
    depth: np.ndarray           # H,W camera-z depth, not ray length
    K: np.ndarray               # OpenCV pinhole intrinsics
    c2w: np.ndarray             # OpenCV camera: x right, y down, z forward
    view_id: str
    normals: np.ndarray | None = None  # H,W,3 WORLD-space normals
    confidence: np.ndarray | None = None
    opacity: np.ndarray | None = None
    features: np.ndarray | None = None
    background_depth: np.ndarray | None = None  # trusted background return, only at depth==0
    background_confidence: np.ndarray | None = None

    def __post_init__(self):
        self.depth = np.asarray(self.depth, dtype=float)
        self.K = np.asarray(self.K, dtype=float)
        self.c2w = np.asarray(self.c2w, dtype=float)
        if self.depth.ndim != 2 or min(self.depth.shape) < 3:
            raise ValueError('depth must have shape H,W with H,W >= 3')
        if self.K.shape != (3,3) or not np.isfinite(self.K).all() or self.K[0,0] <= 0 or self.K[1,1] <= 0:
            raise ValueError('invalid pinhole K')
        if not np.allclose(self.K[2], [0,0,1]) or abs(self.K[0,1])+abs(self.K[1,0]) > 1e-10:
            raise ValueError('only zero-skew pinhole intrinsics are supported')
        if self.c2w.shape != (4,4) or not np.isfinite(self.c2w).all() or not np.allclose(self.c2w[3],[0,0,0,1]):
            raise ValueError('invalid c2w')
        R = self.c2w[:3,:3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5):
            raise ValueError('c2w must be a rigid, right-handed transform; align scale first')
        self.view_id = str(self.view_id)
        if not self.view_id:
            raise ValueError('view_id cannot be empty')
        valid = np.isfinite(self.depth) & (self.depth > 0)
        self.depth = np.where(valid, self.depth, 0.)
        h,w = self.depth.shape
        u,v = np.meshgrid(np.arange(w), np.arange(h))
        rays = np.stack([(u-self.K[0,2])/self.K[0,0], (v-self.K[1,2])/self.K[1,1], np.ones_like(u)], -1)
        self.points = (rays*self.depth[...,None]) @ R.T + self.c2w[:3,3]
        if self.normals is None:
            dx = np.zeros_like(self.points); dy = np.zeros_like(dx)
            dx[:,1:-1] = self.points[:,2:]-self.points[:,:-2]
            dy[1:-1] = self.points[2:]-self.points[:-2]
            n = np.cross(dx,dy)
            neighbors = np.zeros_like(valid)
            neighbors[1:-1,1:-1] = (valid[1:-1,2:] & valid[1:-1,:-2] & valid[2:,1:-1] & valid[:-2,1:-1])
            n[~neighbors] = 0
        else:
            n = np.asarray(self.normals, dtype=float).copy()
            if n.shape != (h,w,3):
                raise ValueError('normals must have shape H,W,3 in world coordinates')
        lengths = np.linalg.norm(n, axis=-1)
        ok = np.isfinite(n).all(-1) & (lengths > 1e-10) & valid
        n = np.divide(n, lengths[...,None], out=np.zeros_like(n), where=ok[...,None])
        to_camera = self.c2w[:3,3] - self.points
        n[np.sum(n*to_camera,axis=-1) < 0] *= -1
        self.normals = n
        for name in ('confidence','opacity'):
            a = getattr(self,name)
            a = np.ones((h,w)) if a is None else np.asarray(a,dtype=float)
            if a.shape != (h,w) or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
                raise ValueError(f'{name} must be finite H,W in [0,1]')
            setattr(self,name,a)
        if self.features is None:
            feat = np.zeros((h,w))
            # No wraparound at image borders. Missing data boundaries are features.
            for axis in (0,1):
                a=[slice(None),slice(None)]; b=a.copy()
                a[axis]=slice(0,-1); b[axis]=slice(1,None)
                a=tuple(a); b=tuple(b)
                pair=valid[a]&valid[b]
                jump=np.abs(self.depth[a]-self.depth[b]) > .03*np.maximum(np.minimum(self.depth[a],self.depth[b]),1e-9)
                normal_jump=np.sum(n[a]*n[b],-1) < np.cos(np.deg2rad(30))
                edge=(pair & (jump|normal_jump)) | (valid[a]^valid[b])
                feat[a]=np.maximum(feat[a],edge); feat[b]=np.maximum(feat[b],edge)
            self.features=feat
        else:
            self.features=np.asarray(self.features,dtype=float)
            if self.features.shape!=(h,w) or not np.isfinite(self.features).all() or np.any((self.features<0)|(self.features>1)):
                raise ValueError('features must be finite H,W in [0,1]')
        bg = np.zeros((h,w)) if self.background_depth is None else np.asarray(self.background_depth,dtype=float)
        bc = np.ones((h,w)) if self.background_confidence is None else np.asarray(self.background_confidence,dtype=float)
        if bg.shape!=(h,w) or not np.isfinite(bg).all() or np.any(bg<0):
            raise ValueError('background_depth must be finite nonnegative H,W camera-z depth')
        if bc.shape!=(h,w) or not np.isfinite(bc).all() or np.any((bc<0)|(bc>1)):
            raise ValueError('background_confidence must be finite H,W in [0,1]')
        self.background_depth=np.where(valid,0,bg)
        self.background_confidence=bc
        self.valid=valid

    @classmethod
    def load(cls, path, fallback_id):
        with np.load(path,allow_pickle=False) as d:
            kw={k:d[k] for k in ('normals','confidence','opacity','features','background_depth','background_confidence') if k in d}
            return cls(d['depth'],d['K'],d['c2w'],str(d['view_id'].item()) if 'view_id' in d else str(fallback_id),**kw)
