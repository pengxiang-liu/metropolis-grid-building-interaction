# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the SGD optimizer using the PyTorch library.
"""

import torch


# ----------------------------------------------------------------------- #
# SGD optimizer
def SGD(params, lr = 1e-4, momentum = 0.9, weight_decay = 1e-4):
    """
    Create the SGD optimizer.
    Args:
    - params: Trainable parameters or parameter-group dictionaries.
    - lr (float): Initial learning rate.
    - momentum (float): Momentum factor.
    - weight_decay (float): L2 penalty coefficient.
    Returns:
    - torch.optim.SGD: Configured optimizer.
    """
    return torch.optim.SGD(
        params, 
        lr = lr, 
        momentum = momentum, 
        weight_decay = weight_decay, 
    )