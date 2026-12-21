import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def roi_pool_one(feat: torch.Tensor, cx: torch.Tensor, cy: torch.Tensor, w: torch.Tensor, h: torch.Tensor, expand: float = 1.0) -> torch.Tensor:
    _, _, fh, fw = feat.shape
    bw = (w * expand).clamp(1e-3, 1.0)
    bh = (h * expand).clamp(1e-3, 1.0)
    x1 = int(((cx - bw / 2).clamp(0, 1) * fw).item())
    y1 = int(((cy - bh / 2).clamp(0, 1) * fh).item())
    x2 = int(math.ceil(((cx + bw / 2).clamp(0, 1) * fw).item()))
    y2 = int(math.ceil(((cy + bh / 2).clamp(0, 1) * fh).item()))
    x2 = max(x1 + 1, min(fw, x2))
    y2 = max(y1 + 1, min(fh, y2))
    return feat[:, :, y1:y2, x1:x2].mean(dim=(0, 2, 3))


def relation_graph(
    features: Dict[str, torch.Tensor],
    labels: List[torch.Tensor],
    bg_eta: float,
    use_object: bool,
    use_background: bool,
    graph_design: str = "full",
) -> Optional[torch.Tensor]:
    graphs = []
    for bi, lab in enumerate(labels):
        if lab.numel() == 0:
            continue
        for row in lab[: min(8, lab.shape[0])]:
            _, cx, cy, w, h = row.to(features["fused"].device)
            obj_nodes, bg_nodes = [], []
            for key in ["rgb", "tir", "fused"]:
                feat = features[key][bi : bi + 1]
                obj = roi_pool_one(feat, cx, cy, w, h, expand=1.0)
                bg = roi_pool_one(feat, cx, cy, w, h, expand=1.5) - obj
                obj_nodes.append(obj)
                bg_nodes.append(bg)
            all_nodes = obj_nodes + bg_nodes
            min_dim = min(node.numel() for node in all_nodes)
            obj_nodes = [node[:min_dim] for node in obj_nodes]
            bg_nodes = [node[:min_dim] for node in bg_nodes]
            nodes = torch.stack(obj_nodes + bg_nodes, dim=0)
            nodes = F.normalize(F.layer_norm(nodes, nodes.shape[-1:]), dim=-1)
            gram = nodes @ nodes.t()
            weight = torch.zeros_like(gram)
            if use_object and graph_design == "rgb_t_object":
                weight[0, 1] = weight[1, 0] = 1.0
            elif use_object:
                for p, q in [(0, 1), (0, 2), (1, 2)]:
                    weight[p, q] = weight[q, p] = 1.0
            if use_background:
                for p, q in [(0, 3), (1, 4), (2, 5)]:
                    weight[p, q] = weight[q, p] = 1.0
            if use_background and graph_design == "full":
                for p, q in [(3, 4), (3, 5), (4, 5)]:
                    weight[p, q] = weight[q, p] = bg_eta
            enabled_edges = torch.triu(weight, diagonal=1) > 0
            graphs.append((gram * weight)[enabled_edges])
    if not graphs:
        return None
    return torch.stack(graphs, dim=0)


def relation_loss(
    student_feat: Dict[str, torch.Tensor],
    teacher_feat: Dict[str, torch.Tensor],
    labels: List[torch.Tensor],
    bg_eta: float,
    use_object: bool,
    use_background: bool,
    graph_design: str = "full",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    gs = relation_graph(student_feat, labels, bg_eta, use_object, use_background, graph_design)
    gt = relation_graph(teacher_feat, labels, bg_eta, use_object, use_background, graph_design)
    ref = student_feat["fused"]
    if gs is None or gt is None:
        zero = ref.sum() * 0.0
        return zero, {"loss_rel": 0.0, "rel_var": 0.0}
    loss = F.smooth_l1_loss(gs, gt.detach())
    return loss, {"loss_rel": float(loss.detach()), "rel_var": float(gs.detach().var())}
