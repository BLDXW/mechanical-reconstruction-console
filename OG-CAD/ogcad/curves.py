"""Connected sharp-edge chains, line/circle fitting and bounded vertex projection."""

import numpy as np


def chains(edges):
    adj = {}
    for a, b in edges:
        adj.setdefault(int(a), set()).add(int(b))
        adj.setdefault(int(b), set()).add(int(a))
    unused = {tuple(sorted((int(a), int(b)))) for a, b in edges}
    result = []
    starts = [v for v in adj if len(adj[v]) != 2] + list(adj)
    for start in starts:
        for nb in sorted(adj[start]):
            if tuple(sorted((start, nb))) not in unused:
                continue
            path = [start]
            prev, cur = start, nb
            while True:
                unused.remove(tuple(sorted((prev, cur))))
                path.append(cur)
                if cur == start or len(adj[cur]) != 2:
                    break
                nxt = next(x for x in adj[cur] if x != prev)
                if tuple(sorted((cur, nxt))) not in unused:
                    break
                prev, cur = cur, nxt
            result.append(path)
    return result


def fit(points, tolerance):
    p = np.asarray(points)
    center = p.mean(0)
    _, s, basis = np.linalg.svd(p - center, full_matrices=False)
    t = (p - center) @ basis[0]
    line = center + t[:, None] * basis[0]
    if np.max(np.linalg.norm(line - p, axis=1)) <= tolerance:
        return {
            "type": "line",
            "center": center.tolist(),
            "direction": basis[0].tolist(),
        }, line
    xy = (p - center) @ basis[:2].T
    if len(p) < 5 or s[1] < 1e-10:
        return None, p
    A = np.column_stack([2 * xy, np.ones(len(p))])
    sol = np.linalg.lstsq(A, (xy * xy).sum(1), rcond=None)[0]
    radius2 = sol[2] + sol[:2] @ sol[:2]
    if radius2 <= 0:
        return None, p
    r = np.sqrt(radius2)
    delta = xy - sol[:2]
    lengths = np.linalg.norm(delta, axis=1)
    if np.min(lengths) < 1e-10:
        return None, p
    projected = center + (sol[:2] + r * delta / lengths[:, None]) @ basis[:2]
    if np.max(np.linalg.norm(projected - p, axis=1)) > tolerance:
        return None, p
    return {
        "type": "circle",
        "center": (center + sol[:2] @ basis[:2]).tolist(),
        "normal": basis[2].tolist(),
        "radius": float(r),
    }, projected


def process(source, out, angle=35, tolerance=0.002):
    import trimesh, json
    from pathlib import Path

    mesh = trimesh.load(source, force="mesh", process=False)
    edges = mesh.face_adjacency_edges[mesh.face_adjacency_angles > np.deg2rad(angle)]
    # Boundary chains are candidates too, but never fill holes.
    unique, counts = np.unique(np.sort(mesh.edges, axis=1), axis=0, return_counts=True)
    edges = np.unique(np.vstack([edges, unique[counts == 1]]), axis=0)
    curves = []
    vertices = mesh.vertices.copy()
    for ids in chains(edges):
        if len(ids) < 3:
            continue
        params, projected = fit(vertices[ids], tolerance)
        if params is None:
            continue
        params["vertices"] = ids
        curves.append(params)
        # Keep endpoints/junctions fixed to avoid disconnecting intersecting chains.
        vertices[ids[1:-1]] = projected[1:-1]
    before = mesh.triangles_cross
    after = np.cross(
        vertices[mesh.faces[:, 1]] - vertices[mesh.faces[:, 0]],
        vertices[mesh.faces[:, 2]] - vertices[mesh.faces[:, 0]],
    )
    accepted = bool(np.all(np.einsum("ij,ij->i", before, after) > 0))
    if accepted:
        mesh.vertices = vertices
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mesh.export(out / "curves.ply", encoding="ascii")
    (out / "curves.json").write_text(
        json.dumps({"curves": curves, "projection_accepted": accepted}, indent=2)
    )
    return out / "curves.ply"
