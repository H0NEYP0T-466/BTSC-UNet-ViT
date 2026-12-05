"""
EfficientNetV2-B2 classifier definition.

Thin wrapper over timm so the exact backbone used in training is reproducible
from one place. The trained checkpoint stores its weights under a `backbone.`
prefix (the training notebook wrapped timm in EffNetV2Classifier), so loading
must go through `strip_backbone_prefix` below or `strict=True` will fail.
"""
from typing import Optional

import timm

from app.config import settings


def get_effnetv2b2_model(
    num_classes: Optional[int] = None,
    pretrained: bool = False,
    drop_path_rate: Optional[float] = None,
):
    """Build the EfficientNetV2-B2 backbone with a 4-way classification head."""
    kwargs = {
        "pretrained": pretrained,
        "num_classes": num_classes or settings.EFFNETV2B2_NUM_CLASSES,
    }
    if drop_path_rate is not None:
        kwargs["drop_path_rate"] = drop_path_rate
    return timm.create_model(settings.EFFNETV2B2_MODEL_NAME, **kwargs)


def strip_backbone_prefix(state_dict: dict) -> dict:
    """
    Remove the ``backbone.`` prefix the training notebook's wrapper added.

    EffNetV2Classifier held timm as ``self.backbone``, so every key in the saved
    checkpoint is ``backbone.<timm key>``. A bare ``timm.create_model`` needs the
    bare key names.
    """
    return {
        (key[len("backbone."):] if key.startswith("backbone.") else key): value
        for key, value in state_dict.items()
    }
