# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates feature extraction backbones for vision networks.
"""

import timm

from .resnet import create_resnet
from .swin import create_swin


# ----------------------------------------------------------------------- #
# Create a backbone with num_classes defaulting to 0.
def create_backbone(name, **kwargs):
    """
    Create a backbone with num_classes defaulting to 0.
    Args:
    - name (str): Backbone name, or "resnet" / "swin" for defaults.
    - kwargs: Arguments forwarded to the selected model builder.
    Returns:
    - torch.nn.Module: Initialized backbone.
    Raises:
    - ValueError: If the backbone name is unknown.
    """
    if isinstance(name, str):
        if name in ("resnet", "resnet18", "resnet34", "resnet50",
                    "resnet101", "resnet152"):
            return create_resnet(
                "resnet50" if name == "resnet" else name, **kwargs
            )
        if name in ("swin", "swin_v2_t", "swin_v2_s", "swin_v2_b"):
            return create_swin(
                "swin_v2_b" if name == "swin" else name, **kwargs
            )

    if not isinstance(name, str) or not timm.is_model(name):
        raise ValueError("Unknown backbone: {}".format(name))

    kwargs.setdefault("num_classes", 0)
    model = timm.create_model(model_name = name, **kwargs)
    return model
