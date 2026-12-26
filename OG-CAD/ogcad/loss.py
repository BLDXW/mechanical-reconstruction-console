"""Differentiable feature-aware normal consistency, fixed reference edge weights."""


def make_loss(angle_degrees=35.0, sharp_weight=0.02):
    import torch, math

    cache = {}

    def loss(mesh):
        v = mesh.verts_packed()
        f = mesh.faces_packed()
        if "pairs" not in cache:
            edges = {}
            for i, face in enumerate(f.detach().cpu().tolist()):
                for a, b in zip(face, face[1:] + face[:1]):
                    edges.setdefault(tuple(sorted((a, b))), []).append(i)
            pairs = [x for x in edges.values() if len(x) == 2]
            cache["pairs"] = torch.tensor(
                pairs, device=v.device, dtype=torch.long
            ).reshape(-1, 2)
        pairs = cache["pairs"]
        n = torch.nn.functional.normalize(
            torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1),
            dim=-1,
        )
        if not len(pairs):
            return v.sum() * 0
        dot = (n[pairs[:, 0]] * n[pairs[:, 1]]).sum(-1).clamp(-1, 1)
        if "weights" not in cache:
            cache["weights"] = torch.where(
                dot.detach() < math.cos(math.radians(angle_degrees)), sharp_weight, 1.0
            )
        return (cache["weights"] * (1 - dot)).mean()

    return loss
