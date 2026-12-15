"""Canonical target ordering used by every baseline."""

SCALES = (0.0, 0.4, 0.8, 1.2, 1.6)
METRICS = (
    "hpsv3",
    "qrealign_quality",
    "qrealign_aesthetic",
    "dinov3_effect_to_scale0",
)
PROMPT_TYPES = ("minimal", "core", "context_1", "context_2")

TARGET_FIELDS = {metric: "{}_mean".format(metric) for metric in METRICS}
TARGET_SHAPE = (len(SCALES), len(METRICS))
