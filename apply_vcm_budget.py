"""Apply the VCM budget fix to a verified external FA-HDTSDF source tree."""
import argparse
import hashlib
from pathlib import Path
import os
import tempfile

BEFORE = '5f19a45efd7ca024133e8118186d423f75f35f88335c3fd8991f8c4b91cbc4dd'
AFTER = '14a2a7e83a3cae87fec3fb08270ad25ea03d302af05b032e2aa7b1f47a242881'
REPLACEMENT = r'''class _FeatureBudgetExceeded(Exception):
    pass


def collect_frames(frames, spacing, stride=2, max_points=12000):
    """Try the requested pixel stride first. Keep spatial scale and all cameras."""
    frames = list(frames)
    limit = max((max(f.valid.shape) for f in frames), default=1)
    while True:
        try:
            obs = _collect_once(frames, spacing, stride, max_points)
        except _FeatureBudgetExceeded:
            if stride >= limit:
                raise MemoryError("feature point budget exceeded even at maximum stride") from None
        else:
            print(f"VCM feature stride={stride}, sites={len(obs.points)}, budget={max_points}", flush=True)
            return obs
        stride = min(limit, stride * 2)
        print(f"VCM feature budget exceeded, retrying with stride={stride}", flush=True)


def _collect_once(frames, spacing, stride, max_points):
    """Aggregate multiview samples while retaining separated normal modes.
    Scatter is an empirical geometric uncertainty proxy, not calibrated sensor noise.
    Never count multiple pixels of a single camera as independent views.
    """
    if spacing<=0 or stride<1:raise ValueError('positive spacing and stride required')
    frames=list(frames)
    if len({f.view_id for f in frames})!=len(frames):raise ValueError('duplicate view_id')
    groups={}
    sites = 0
    for frame in frames:
        mask=frame.valid & (np.linalg.norm(frame.normals,axis=-1)>.5) & (frame.confidence*frame.opacity>.05)
        sampled=np.zeros(mask.shape,bool); sampled[::stride,::stride]=True; mask &= sampled
        for p,n,c in zip(frame.points[mask],frame.normals[mask],(frame.confidence*frame.opacity)[mask]):
            # Per spatial voxel retain normal modes (>30deg apart) separately.
            key=tuple(np.floor(p/spacing).astype(np.int64))
            modes=groups.setdefault(key,[])
            chosen=None
            for mode in modes:
                if n@mode['normal']>np.cos(np.pi/6):chosen=mode;break
            if chosen is None:
                sites += 1
                if sites > max_points:
                    raise _FeatureBudgetExceeded
                chosen=dict(normal=n,points=[],normals=[],confidence=[],views=set()); modes.append(chosen)
            chosen['points'].append(p); chosen['normals'].append(n); chosen['confidence'].append(c); chosen['views'].add(frame.view_id)
    points=[]; normals=[]; conf=[]; covariance=[]; counts=[]; view_groups=[]
    for modes in groups.values():
        for mode in modes:
            p=np.array(mode['points']); w=np.array(mode['confidence']); center=np.average(p,axis=0,weights=w)
            delta=p-center; cov=(delta*w[:,None]).T@delta/w.sum()
            points.append(center); normals.append(np.average(mode['normals'],axis=0,weights=w)); conf.append(w.mean());covariance.append(cov);counts.append(len(mode['views']));view_groups.append(tuple(sorted(mode['views'])))
    if len(points)<20:raise ValueError('too few valid feature samples')
    if len(points)>max_points:raise MemoryError('feature point budget exceeded; increase stride or spacing explicitly')
    # Distinct sites may occupy the same spatial voxel but must not coincide exactly.
    points=np.array(points); _,keep=np.unique(points,axis=0,return_index=True)
    return Observations(points[keep],np.array(normals)[keep],np.array(conf)[keep],np.array(covariance)[keep],np.array(counts)[keep],oriented=False,view_groups=[view_groups[i] for i in keep])


'''


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing fa_hdtsdf")
    args = parser.parse_args()
    path = args.root / "fa_hdtsdf/feature_detection/pipeline.py"
    original = path.read_text(encoding="utf-8")
    if digest(original) == AFTER:
        print("Already patched")
        return
    if digest(original) != BEFORE:
        raise SystemExit("Unknown source revision. No files changed.")
    fixed = original[:original.index("def collect_frames")] + REPLACEMENT + original[original.index("def detect("):]
    if digest(fixed) != AFTER:
        raise SystemExit("Patch verification failed")
    compile(fixed, str(path), "exec")
    backup = path.with_suffix(".py.before-vcm")
    with backup.open("xb") as out:
        out.write(path.read_bytes())
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(fixed.encode("utf-8"))
    try:
        os.chmod(temp.name, path.stat().st_mode)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    print("Patched", path)


if __name__ == "__main__":
    main()
