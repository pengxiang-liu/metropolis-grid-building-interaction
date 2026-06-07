# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the reconstruction loss function for the neural 
network training.
"""

import torch
from torch.nn import MSELoss


# ----------------------------------------------------------------------- #
# create the reconstruction loss function
def recon_loss(cfg, output, target):

    def calculate_loss(output, target):
        loss_func = MSELoss()
        return loss_func(output, target)

    match output:
        case dict():
            total_loss = 0
            total_loss += calculate_loss(output["decode"], target)
            total_loss += output["aux"].mean()  # KL divergence
            return total_loss
        case _:
            raise TypeError("The output type is not supported.")