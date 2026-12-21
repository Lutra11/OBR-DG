"""First-party OBR-DG innovation modules used by the official detector bridge."""

from obr_dg.modules.baselines import MixStyleHook, prediction_jsd
from obr_dg.modules.ema_teacher import FeatureCapture, consistency_ramp, ema_teacher_forward
from obr_dg.modules.mcpda import augment_inputs, mcpda
from obr_dg.modules.obrc import relation_loss

RELATION_METHODS = {
    "obr_dg",
    "object_relation",
    "obr_dg_no_object",
    "obr_dg_no_background",
    "obr_dg_no_ema",
}
MCPDA_METHODS = {
    "mcpda",
    "obr_dg",
    "object_relation",
    "obr_dg_no_object",
    "obr_dg_no_background",
    "obr_dg_no_ema",
}
FORMAL_METHODS = {"source_only", "augmix", "mixstyle", *MCPDA_METHODS}

__all__ = [
    "FORMAL_METHODS",
    "MCPDA_METHODS",
    "RELATION_METHODS",
    "FeatureCapture",
    "MixStyleHook",
    "augment_inputs",
    "consistency_ramp",
    "ema_teacher_forward",
    "mcpda",
    "prediction_jsd",
    "relation_loss",
]
