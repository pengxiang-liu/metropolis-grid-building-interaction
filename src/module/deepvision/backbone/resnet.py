# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates ResNet backbones using timm.
"""

import timm


# ----------------------------------------------------------------------- #
# Create a ResNet backbone.
def create_resnet(name = "resnet50", **kwargs):
    """
    Create a ResNet backbone with num_classes defaulting to 0.
    Args:
    - name (str): ResNet variant registered in timm.
    - kwargs: Arguments forwarded to timm.create_model.
    Returns:
    - torch.nn.Module: Initialized ResNet backbone.
    """
    kwargs.setdefault("num_classes", 0)
    model = timm.create_model(model_name = name, **kwargs)
    return model
