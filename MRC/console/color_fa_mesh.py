import argparse, pathlib, numpy as np, open3d as o
from scipy.spatial import cKDTree

p = argparse.ArgumentParser()
p.add_argument("--mesh", required=True)
p.add_argument("--points", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
if pathlib.Path(a.output).exists():
    p.error("output already exists")
m = o.io.read_triangle_mesh(a.mesh)
if not len(m.triangles):
    raise ValueError("nonempty mesh required")
if m.has_vertex_colors():
    import shutil

    shutil.copyfile(a.mesh, a.output)
    raise SystemExit(0)
cloud = o.io.read_point_cloud(a.points)
if not len(cloud.points) or not cloud.has_colors():
    raise ValueError("colored cloud required")
_, idx = cKDTree(np.asarray(cloud.points)).query(np.asarray(m.vertices))
m.vertex_colors = o.utility.Vector3dVector(np.asarray(cloud.colors)[idx])
m.compute_vertex_normals()
if not o.io.write_triangle_mesh(a.output, m):
    raise RuntimeError("mesh write failed")
print("nearest-point color transfer complete; not calibrated texture")
