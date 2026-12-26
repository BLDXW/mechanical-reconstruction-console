"""Triangle mesh to STL and standards-based 3MF (explicit millimeters)."""

import argparse, struct, zipfile
import xml.etree.ElementTree as E
from pathlib import Path
import numpy as np


def export(source, output, scale):
    if scale <= 0:
        raise ValueError("scale must be positive")
    from ogcad.fa_local import read_mesh

    v, f, _ = read_mesh(source)
    v = v * scale
    if not len(f) or not np.isfinite(v).all():
        raise ValueError("empty or nonfinite mesh")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "mesh.stl").open("wb") as h:
        h.write(b"OG-CAD; geometry validation required".ljust(80, b" "))
        h.write(struct.pack("<I", len(f)))
        for tri in v[f]:
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n /= max(np.linalg.norm(n), 1e-30)
            h.write(struct.pack("<12fH", *n, *tri.ravel(), 0))
    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    E.register_namespace("", ns)

    def el(tag, attrs={}, parent=None):
        return (
            E.Element("{" + ns + "}" + tag, attrs)
            if parent is None
            else E.SubElement(parent, "{" + ns + "}" + tag, attrs)
        )

    root = el("model", {"unit": "millimeter"})
    resources = el("resources", parent=root)
    obj = el("object", {"id": "1", "type": "model"}, resources)
    mesh = el("mesh", parent=obj)
    vertices = el("vertices", parent=mesh)
    triangles = el("triangles", parent=mesh)
    for p in v:
        el("vertex", dict(zip(("x", "y", "z"), map(str, p))), vertices)
    for t in f:
        el("triangle", dict(zip(("v1", "v2", "v3"), map(str, t))), triangles)
    build = el("build", parent=root)
    el("item", {"objectid": "1"}, build)
    with zipfile.ZipFile(out / "mesh.3mf", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "3D/3dmodel.model", E.tostring(root, encoding="utf-8", xml_declaration=True)
        )
        z.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>',
        )
        z.writestr(
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>',
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--millimeters-per-unit", type=float, required=True)
    a = p.parse_args()
    export(a.source, a.output, a.millimeters_per_unit)
