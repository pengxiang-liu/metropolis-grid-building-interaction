# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates Swin V2 backbones using torchvision.
"""

from torch import nn
from torchvision import models


# ----------------------------------------------------------------------- #
# Create a Swin V2 backbone.
def create_swin(name = "swin_v2_b", pretrained = False, num_classes = 0,
                **kwargs):
    """
    Create a Swin V2 backbone with an optional prediction head.
    Args:
    - name (str): Swin V2 variant registered in torchvision.
    - pretrained (bool): Load the default pretrained weights.
    - num_classes (int): Output dimension, or 0 for feature extraction.
    - kwargs: Arguments forwarded to the torchvision model builder.
    Returns:
    - torch.nn.Module: Initialized Swin V2 backbone.
    """
    kwargs.setdefault("weights", "DEFAULT" if pretrained else None)
    model = getattr(models, name)(**kwargs)

    if num_classes == 0:
        model.head = nn.Identity()
    elif num_classes != model.num_classes:
        model.head = nn.Linear(model.head.in_features, num_classes)
    model.num_classes = num_classes
    return model
