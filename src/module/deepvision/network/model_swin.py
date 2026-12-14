# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the Swin prediction model.
"""

import os
import torch

from deepvision.backbone import create_backbone


# ----------------------------------------------------------------------- #
# Create the Swin V2-B prediction model.
def swin_v2_b(cfg):
    """
    Create a Swin V2-B model with optional Satlas backbone weights.
    Args:
    - cfg (dict): Output dimension, pretraining settings and weight paths.
    Returns:
    - torch.nn.Module: Swin with the configured prediction head.
    """
    num_classes = cfg["basic"]["num_classes"]
    model = create_backbone(
        "swin_v2_b", num_classes = num_classes, pretrained = False
    )

    # load the pretrained backbone without the original prediction head
    if cfg["basic"]["pretrain_backbone"] == True:
        fp_pth = cfg["network"]["pretrained_weights"]["swin_v2_b"]["backbone"]
        if not os.path.isfile(fp_pth):
            os.makedirs(os.path.dirname(os.path.abspath(fp_pth)), exist_ok = True)
            url = ("https://huggingface.co/allenai/satlas-pretrain/"
                   "resolve/main/satlas-model-v1-highres.pth")
            torch.hub.download_url_to_file(url, fp_pth)
        weights = torch.load(fp_pth, map_location = "cpu", weights_only = True)
        prefix = "backbone.backbone."
        weights = {
            k[len(prefix):]: v for k, v in weights.items()
            if k.startswith(prefix) and not k.startswith(prefix + "head.")
        }
        # keep the task head and require all backbone weights to match
        weights.update({k: v for k, v in model.state_dict().items()
                        if k.startswith("head.")})
        model.load_state_dict(weights, strict = True)

    return model
