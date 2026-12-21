from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .pedestrian import region_weights, smallness


def relation_matrices(features: Dict[str, torch.Tensor], labels: List[torch.Tensor],
                      bg_expand: float = 1.5):
    """Return one six-node Gram matrix and node-validity mask per person."""
    streams = [features[key] for key in ("rgb", "tir", "fused")]
    channels = min(feat.shape[1] for feat in streams)
    matrices, valid_nodes = [], []
    for bi, lab in enumerate(labels):
        if not lab.numel():
            continue
        lab = lab.to(streams[0])
        regions = {}
        pooled, valid = [], []
        for feat in streams:
            shape = feat.shape[-2:]
            if shape not in regions:
                regions[shape] = region_weights(lab, *shape, bg_expand)
            weights, mask = regions[shape]
            vectors = weights @ feat[bi].flatten(1).t()
            # A fixed channel projection keeps the entire fusion vector in the graph.
            if vectors.shape[1] != channels:
                vectors = F.adaptive_avg_pool1d(vectors.unsqueeze(1), channels).squeeze(1)
            pooled.append(vectors)
            valid.append(mask)
        # [2N, 3, C] -> [N, 6, C], ordered Ro, To, Fo, Rb, Tb, Fb.
        nodes = torch.cat(torch.stack(pooled, dim=1).chunk(2, dim=0), dim=1)
        nodes = F.normalize(F.layer_norm(nodes, (channels,)), dim=-1, eps=1e-6)
        matrices.append(nodes @ nodes.transpose(1, 2))
        valid_nodes.append(torch.cat(torch.stack(valid, dim=1).chunk(2, dim=0), dim=1))
    if not matrices:
        return None, None
    return torch.cat(matrices), torch.cat(valid_nodes)


def _edges(bg_eta: float, use_object: bool, use_background: bool, graph_design: str):
    edges = []
    if use_object:
        edges.append((0, 1, 1.0))
        if graph_design != "rgb_t_object":
            edges.extend([(0, 2, 1.0), (1, 2, 1.0)])
    if use_background:
        edges.extend([(0, 3, 1.0), (1, 4, 1.0), (2, 5, 1.0)])
        if graph_design == "full" and bg_eta > 0:
            edges.extend([(3, 4, bg_eta), (3, 5, bg_eta), (4, 5, bg_eta)])
    return edges


def relation_graph(
    features: Dict[str, torch.Tensor],
    labels: List[torch.Tensor],
    bg_eta: float,
    use_object: bool,
    use_background: bool,
    graph_design: str = "full",
    bg_expand: float = 1.5,
) -> Optional[torch.Tensor]:
    matrices, valid = relation_matrices(features, labels, bg_expand)
    edges = _edges(bg_eta, use_object, use_background, graph_design)
    if matrices is None or not edges:
        return None
    i, j, weights = zip(*edges)
    return matrices[:, i, j] * matrices.new_tensor(weights) * (valid[:, i] & valid[:, j])


def relation_loss(
    student_feat: Dict[str, torch.Tensor],
    teacher_feat: Dict[str, torch.Tensor],
    labels: List[torch.Tensor],
    bg_eta: float,
    use_object: bool,
    use_background: bool,
    graph_design: str = "full",
    bg_expand: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    gs, valid = relation_matrices(student_feat, labels, bg_expand)
    edges = _edges(bg_eta, use_object, use_background, graph_design)
    if gs is None or not edges:
        return student_feat["fused"].sum() * 0, {"loss_rel": 0.0, "rel_var": 0.0}
    with torch.no_grad():
        gt, teacher_valid = relation_matrices(teacher_feat, labels, bg_expand)
    i, j, weights = zip(*edges)
    valid = valid & teacher_valid
    weight = gs.new_tensor(weights) * (valid[:, i] & valid[:, j])
    # Weight the loss linearly, without squaring eta in the Huber quadratic region.
    values = gs[:, i, j]
    errors = F.smooth_l1_loss(values, gt[:, i, j], beta=0.1, reduction="none")
    mass = weight.sum(1)
    per_person = (weight * errors).sum(1) / mass.clamp_min(1e-8)
    wh = torch.cat([lab[:, 3:5] for lab in labels if lab.numel()]).to(gs)
    importance = (1 + 0.5 * smallness(wh)) * (mass > 0)
    loss = (per_person * importance).sum() / importance.sum().clamp_min(1)
    return loss, {"loss_rel": float(loss.detach()), "rel_var": float(values.detach().var(unbiased=False))}
