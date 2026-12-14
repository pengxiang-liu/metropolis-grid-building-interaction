# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the neural network model based on given configuration 
file. 
"""

import torch

from .model_resnet import *
from .model_swin import *
from .model_vae import *
from .model_mubex import *


# ----------------------------------------------------------------------- #
# create the model
def create_model(cfg):
    """
    Create a model and optionally load its pretrained weights.
    Args:
    - cfg (dict): Backbone, model mapping and pretrained weight
      settings.
    Returns:
    - torch.nn.Module: Configured prediction model.
    Raises:
    - ValueError: The configured model name resolves to a non-callable.
    """
    
    # check feasibility
    model_name = cfg["network"]["model_zoo"][cfg["basic"]["backbone"]]
    if not callable(eval(model_name)):
        raise ValueError("Unknown Model: {}".format(model_name))
    
    # create the model
    model = eval(model_name)(cfg)

    # load pretrained model
    if cfg["basic"]["pretrain_model"] == True:
        weights_dict = torch.load(
            cfg["network"]["pretrained_weights"][model_name]["model"],
            map_location = "cpu", weights_only = True
        )
        missing_keys, unknown_keys = model.load_state_dict(
            weights_dict, strict = False
        )
        if len(missing_keys) != 0 or len(unknown_keys) != 0:
            print("missing_keys: ", missing_keys)
            print("unknown_keys: ", unknown_keys)

    # return the model
    return model
