"""Adapter from pinned official ICAFusion to first-party OBR-DG modules.

The innovations live under ``obr_dg/modules``. This small adapter only makes
them importable from the upstream training script, whose working directory is
the vendored ICAFusion folder.
"""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.modules import (  # noqa: E402,F401
    FORMAL_METHODS,
    MCPDA_METHODS,
    RELATION_METHODS,
    FeatureCapture,
    MixStyleHook,
    consistency_ramp,
    ema_teacher_forward,
    mcpda,
    prediction_jsd,
    relation_loss,
)
from obr_dg.modules.mcpda import augment_inputs as _augment_inputs  # noqa: E402


def augment_inputs(method, rgb, infrared):
    """Use the formal method registry when routing source-domain inputs."""
    return _augment_inputs(method, rgb, infrared, MCPDA_METHODS)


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
