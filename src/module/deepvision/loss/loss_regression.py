# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines regression loss functions for neural network training.
"""

import torch
from torch.nn import MSELoss


# ----------------------------------------------------------------------- #
# create the mean square error (MSE) loss function
def mean_squared_error_loss(cfg, output, target):
    """
    Compute mean squared error for regression outputs.
    Args:
    - cfg (dict): Task configuration and loss settings.
    - output: Prediction tensors, a list or a dictionary of heads.
    - target (torch.Tensor): Ground-truth values.
    Returns:
    - torch.Tensor: Combined scalar loss.
    """

    # ----------------------------------------------------------------------- #
    # Compute the loss for one prediction tensor.
    def calculate_loss(output, target):
        """Compute the loss for one prediction tensor."""
        loss_func = MSELoss()
        return loss_func(output, target)

    if isinstance(output, dict):
        total_loss = 0
        for k in output.keys():
            weight = cfg["network"]["head"][k]["loss_weight"]
            loss = calculate_loss(output[k], target)
            total_loss += loss * weight
        return total_loss
    if isinstance(output, list):
        total_loss = 0
        for i in range(len(output)):
            loss = calculate_loss(output[i], target)
            total_loss += loss
        return total_loss
    if isinstance(output, torch.Tensor):
        loss = calculate_loss(output, target)
        return loss
