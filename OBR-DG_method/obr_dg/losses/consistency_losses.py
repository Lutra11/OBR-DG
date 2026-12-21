from typing import Dict

import torch
import torch.nn.functional as F


def output_consistency_loss(pred_s: torch.Tensor, pred_t: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred_s.sigmoid(), pred_t.detach().sigmoid())


def feature_l1_loss(feat_s: Dict[str, torch.Tensor], feat_t: Dict[str, torch.Tensor]) -> torch.Tensor:
    return F.l1_loss(feat_s["fused"], feat_t["fused"].detach())


def direct_rgbt_loss(feat_s: Dict[str, torch.Tensor], feat_t: Dict[str, torch.Tensor]) -> torch.Tensor:
    return F.l1_loss(feat_s["rgb"], feat_s["tir"].detach())


def full_gram_loss(feat_s: Dict[str, torch.Tensor], feat_t: Dict[str, torch.Tensor]) -> torch.Tensor:
    def gram(x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x.flatten(2), dim=1)
        return torch.bmm(x.transpose(1, 2), x)

    return F.smooth_l1_loss(gram(feat_s["fused"]), gram(feat_t["fused"]).detach())


def aux_consistency_loss(method: str, pred_s, pred_t, feat_s, feat_t) -> torch.Tensor:
    if method == "prediction_consistency":
        return output_consistency_loss(pred_s, pred_t)
    if method == "feature_l1":
        return feature_l1_loss(feat_s, feat_t)
    if method == "direct_rgbt":
        return direct_rgbt_loss(feat_s, feat_t)
    if method == "full_gram":
        return full_gram_loss(feat_s, feat_t)
    return pred_s.sum() * 0.0
