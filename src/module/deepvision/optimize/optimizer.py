# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the optimizer for the training of deep learning models 
using the PyTorch library.
"""

from .opt_adam import *
from .opt_sgd import *


# ----------------------------------------------------------------------- #
# create the optimizer
def create_optimizer(model, cfg):
    """
    Create an optimizer for trainable parameters.
    Args:
    - model (torch.nn.Module): Model to optimize.
    - cfg (dict): Optimizer name and hyperparameters.
    Returns:
    - torch.optim.Optimizer: Configured optimizer.
    Raises:
    - ValueError: The optimizer name resolves to an unsupported
      callable.
    """

    # get optimizer name
    optimizer_name = cfg["optimizer"]["name"]
    # check feasibility
    if not callable(eval(optimizer_name)):
        raise ValueError("Unknown Optimizer: {}".format(optimizer_name))
    
    # get the parameters
    params = [p for p in model.parameters() if p.requires_grad]

    # create the optimizer
    match optimizer_name:
        case _ if optimizer_name in ["Adam", "AdamW"]:
            optimizer = eval(optimizer_name)(
                params, 
                lr = cfg["optimizer"]["lr"],
                betas = (cfg["optimizer"]["momentum"], 0.999),
                weight_decay = cfg["optimizer"]["weight_decay"]
            )
        case _ if optimizer_name in ["SGD"]:
            optimizer = eval(optimizer_name)(
                params, 
                lr = cfg["optimizer"]["lr"],
                momentum = cfg["optimizer"]["momentum"],
                weight_decay = cfg["optimizer"]["weight_decay"],
            )
        case _:
            raise ValueError(f"Unknown Optimizer: {optimizer_name}")
    
    # return
    return optimizer