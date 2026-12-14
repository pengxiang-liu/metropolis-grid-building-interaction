# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the learning rate scheduler based on the cosine 
annealing strategy.
"""

import math
import torch


# ----------------------------------------------------------------------- #
# create learning rate scheduler
def cosine_annealing(optimizer, num_step: int, epochs: int, warm_up = True,
                     warm_up_epochs = 2, warm_up_factor = 1e-3,
                     end_factor = 1e-6):
    """
    Create a cosine annealing scheduler with optional warm-up.
    Args:
    - optimizer (torch.optim.Optimizer): Optimizer to schedule.
    - num_step (int): Number of training batches per epoch.
    - epochs (int): Total number of training epochs.
    - warm_up (bool): Enable linear warm-up.
    - warm_up_epochs (int): Number of warm-up epochs.
    - warm_up_factor (float): Initial learning rate multiplier.
    - end_factor (float): Final learning rate multiplier.
    Returns:
    - torch.optim.lr_scheduler.LambdaLR: Per-batch scheduler.
    Raises:
    - AssertionError: The step count or epoch count is not positive.
    """
    
    assert num_step > 0 and epochs > 0
    if warm_up is False:
        warm_up_epochs = 0

    # Note: lr_scheduler.step() will be called once before training starts
    # ----------------------------------------------------------------------- #
    # Calculate the learning rate multiplier at a training step.
    def f(x):
        """Calculate the learning rate multiplier at a training step."""
        # during warm_up, lr factor changes from warm_up_factor -> 1
        if warm_up is True and x <= (warm_up_epochs * num_step):
            alpha = float(x) / (warm_up_epochs * num_step)
            return warm_up_factor * (1 - alpha) + alpha
        else:
            # after warm_up, lr factor changes from 1 -> end_factor
            current_step = (x - warm_up_epochs * num_step)
            cosine_steps = (epochs - warm_up_epochs) * num_step
            x = current_step * math.pi / cosine_steps
            return ((1 + math.cos(x)) / 2) * (1 - end_factor) + end_factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda = f)