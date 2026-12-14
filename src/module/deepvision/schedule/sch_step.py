# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the learning rate scheduler which decays the learning 
rate by a factor of gamma every n_interval epochs.
"""

import torch


# ----------------------------------------------------------------------- #
# create the learning rate scheduler
def step(optimizer, num_step: int, epochs: int, n_interval: int, 
         gamma: float, warm_up = True, warm_up_epochs = 1, 
         warm_up_factor = 1e-3):
    """
    Create a step decay scheduler with optional warm-up.
    Args:
    - optimizer (torch.optim.Optimizer): Optimizer to schedule.
    - num_step (int): Number of training batches per epoch.
    - epochs (int): Total number of training epochs.
    - n_interval (int): Epochs between decays after warm-up.
    - gamma (float): Learning rate multiplier at each decay.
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
            # linear warm-up from warm_up_factor to 1
            return warm_up_factor * (1 - alpha) + alpha
        else:
            # decay by gamma every step_size epochs
            current_epoch = (x - warm_up_epochs * num_step) // num_step
            return gamma ** (current_epoch // n_interval)
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda = f)