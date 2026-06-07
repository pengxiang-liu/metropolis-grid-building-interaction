# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the loss function for the neural network training.
"""

from .func_ce import *
from .func_mse import *
from .func_mubex import *
from .func_recon import *


# ----------------------------------------------------------------------- #
# loss function
def create_loss_function(cfg):

    if len(cfg["loss"]["criterion"]) == 0:
        return None
    else:
        def loss_func(output, target):
            total_loss = 0
            for criterion in cfg["loss"]["criterion"]:
                total_loss += eval(criterion)(cfg, output, target)
            return total_loss
        return loss_func