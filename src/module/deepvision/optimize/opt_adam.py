# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the Adam optimizer using the PyTorch library.
"""

import torch


# ----------------------------------------------------------------------- #
# Adam optimizer
def Adam(params, lr = 1e-3, betas = (0.9, 0.999), eps = 1e-8, 
         weight_decay = 0.01, amsgrad = False):
    return torch.optim.Adam(
        params, 
        lr = lr, 
        betas = betas, 
        eps = eps, 
        weight_decay = weight_decay, 
        amsgrad = amsgrad
    )


# ----------------------------------------------------------------------- #
# AdamW optimizer
def AdamW(params, lr = 1e-3, betas = (0.9, 0.999), eps = 1e-8, 
          weight_decay = 0.01, amsgrad = False):
    return torch.optim.AdamW(
        params, 
        lr = lr, 
        betas = betas, 
        eps = eps, 
        weight_decay = weight_decay, 
        amsgrad = amsgrad
    )