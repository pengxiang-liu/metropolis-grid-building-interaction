# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the ResNet prediction models.
"""

import os
import torch

from deepvision.backbone import create_backbone


# ----------------------------------------------------------------------- #
# Create a ResNet model with its prediction head.
def _create_resnet(cfg, name):
    """
    Create a ResNet model with its prediction head.
    Args:
    - cfg (dict): Task configuration containing basic model settings.
    - name (str): Name of the ResNet variant.
    Returns:
    - torch.nn.Module: ResNet with the requested output dimension.
    """
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    model = create_backbone(
        name, num_classes = num_classes,
        pretrained = pretrain_backbone and name not in ("resnet50", "resnet152")
    )

    # load the pretrained backbone without the original prediction head
    if pretrain_backbone == True and name in ("resnet50", "resnet152"):
        fp_pth = cfg["network"]["pretrained_weights"][name]["backbone"]
        if not os.path.isfile(fp_pth):
            os.makedirs(os.path.dirname(os.path.abspath(fp_pth)), exist_ok = True)
            url = ("https://huggingface.co/allenai/satlas-pretrain/"
                   f"resolve/main/sentinel2_{name}_si_rgb.pth")
            torch.hub.download_url_to_file(url, fp_pth)
        weights = torch.load(fp_pth, map_location = "cpu", weights_only = True)
        prefix = "backbone.resnet."
        weights = {
            k[len(prefix):]: v for k, v in weights.items()
            if k.startswith(prefix) and not k.startswith(prefix + "fc.")
        }
        # keep the task head and require all backbone weights to match
        weights.update({k: v for k, v in model.state_dict().items()
                        if k.startswith("fc.")})
        model.load_state_dict(weights, strict = True)

    return model


# ----------------------------------------------------------------------- #
# Create the ResNet-18 prediction model.
def resnet18(cfg):
    """
    Create the ResNet-18 prediction model.
    Args:
    - cfg (dict): Output dimension and backbone pretraining settings.
    Returns:
    - torch.nn.Module: ResNet with the configured prediction head.
    """
    return _create_resnet(cfg, "resnet18")


# ----------------------------------------------------------------------- #
# Create the ResNet-34 prediction model.
def resnet34(cfg):
    """
    Create the ResNet-34 prediction model.
    Args:
    - cfg (dict): Output dimension and backbone pretraining settings.
    Returns:
    - torch.nn.Module: ResNet with the configured prediction head.
    """
    return _create_resnet(cfg, "resnet34")


# ----------------------------------------------------------------------- #
# Create the ResNet-50 prediction model.
def resnet50(cfg):
    """
    Create the ResNet-50 prediction model.
    Args:
    - cfg (dict): Output dimension and backbone pretraining settings.
    Returns:
    - torch.nn.Module: ResNet with the configured prediction head.
    """
    return _create_resnet(cfg, "resnet50")


# ----------------------------------------------------------------------- #
# Create the ResNet-101 prediction model.
def resnet101(cfg):
    """
    Create the ResNet-101 prediction model.
    Args:
    - cfg (dict): Output dimension and backbone pretraining settings.
    Returns:
    - torch.nn.Module: ResNet with the configured prediction head.
    """
    return _create_resnet(cfg, "resnet101")


# ----------------------------------------------------------------------- #
# Create the ResNet-152 prediction model.
def resnet152(cfg):
    """
    Create the ResNet-152 prediction model.
    Args:
    - cfg (dict): Output dimension and backbone pretraining settings.
    Returns:
    - torch.nn.Module: ResNet with the configured prediction head.
    """
    return _create_resnet(cfg, "resnet152")
