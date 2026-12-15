"""Target semantics shared by training and evaluation."""

import numpy as np

from .constants import METRICS, SCALES, TARGET_SHAPE


STRUCTURAL_ZERO_CELLS = ((0.0, "dinov3_effect_to_scale0"),)


def meaningful_target_mask() -> np.ndarray:
    """Mask out cells that are deterministically zero by definition."""

    mask = np.ones(TARGET_SHAPE, dtype=bool)
    for scale, metric in STRUCTURAL_ZERO_CELLS:
        mask[SCALES.index(scale), METRICS.index(metric)] = False
    return mask


def enforce_structural_targets(values: np.ndarray) -> np.ndarray:
    """Return a copy with definitionally-zero target cells fixed to zero."""

    result = np.asarray(values, dtype=np.float64).copy()
    if result.shape[-2:] != TARGET_SHAPE:
        raise ValueError("Expected trailing target shape {}, got {}".format(TARGET_SHAPE, result.shape))
    for scale, metric in STRUCTURAL_ZERO_CELLS:
        result[..., SCALES.index(scale), METRICS.index(metric)] = 0.0
    return result
