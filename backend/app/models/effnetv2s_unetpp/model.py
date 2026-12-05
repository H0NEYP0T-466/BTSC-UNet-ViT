"""EfficientNetV2-S U-Net++ (scSE) segmentation network.

Built with segmentation_models_pytorch exactly as in the training notebook
(BTSC_EffNetV2S_UNetPP_Train_And_Eval.ipynb, build_model()):

    smp.UnetPlusPlus(
        encoder_name="tu-tf_efficientnetv2_s.in21k_ft_in1k",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        decoder_attention_type="scse",
    )

The checkpoint is loaded with strict=True, so the construction must match the
training build key for key — do not substitute a hand-rolled decoder: matching
key names and shapes is not enough, the wiring has to be smp's own.
"""
from typing import Optional

import segmentation_models_pytorch as smp
import torch.nn as nn

from app.config import settings


def get_unetpp_model(encoder_name: Optional[str] = None) -> nn.Module:
    """Build the U-Net++ segmentation network (no weights loaded).

    encoder_weights=None on purpose: the full state dict comes from the
    checkpoint, so no pretrained download is needed at inference time.
    """
    return smp.UnetPlusPlus(
        encoder_name=encoder_name or settings.UNETPP_ENCODER_NAME,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        decoder_attention_type="scse",
    )
