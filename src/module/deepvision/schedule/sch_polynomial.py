# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the learning rate scheduler based on polynomial decay.
"""

import torch


# ----------------------------------------------------------------------- #
# create the learning rate scheduler
def polynomial(optimizer, num_step: int, epochs: int, warm_up = True,
               warm_up_epochs = 1, warm_up_factor = 1e-3):
    """
    Create a polynomial decay scheduler with optional warm-up.
    Args:
    - optimizer (torch.optim.Optimizer): Optimizer to schedule.
    - num_step (int): Number of training batches per epoch.
    - epochs (int): Total number of training epochs.
    - warm_up (bool): Enable linear warm-up.
    - warm_up_epochs (int): Number of warm-up epochs.
    - warm_up_factor (float): Initial learning rate multiplier.
    Returns:
    - torch.optim.lr_scheduler.LambdaLR: Per-batch scheduler.
    Raises:
    - AssertionError: The step count or epoch count is not positive.
    """
    
    assert num_step > 0 and epochs > 0
    if warm_up is False:
        warm_up_epochs = 0

    # ----------------------------------------------------------------------- #
    # Calculate the learning rate multiplier at a training step.
    def f(x):
        """Calculate the learning rate multiplier at a training step."""
        if warm_up is True and x <= (warm_up_epochs * num_step):
            alpha = float(x) / (warm_up_epochs * num_step)
            return warm_up_factor * (1 - alpha) + alpha
        else:
            num = x - warm_up_epochs * num_step
            den = (epochs - warm_up_epochs) * num_step
            return (1 - num / den) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda = f)
