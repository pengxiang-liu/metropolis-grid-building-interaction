# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the scheduler for the training of deep learning models 
using the PyTorch library.
"""

from .sch_annealing import *
from .sch_polynomial import *
from .sch_step import *


# ----------------------------------------------------------------------- #
# create learning rate scheduler
def create_scheduler(optimizer, cfg, num_step: int):
    """
    Create the configured per-batch learning rate scheduler.
    Args:
    - optimizer (torch.optim.Optimizer): Optimizer to schedule.
    - cfg (dict): Scheduler settings and total epoch count.
    - num_step (int): Number of training batches per epoch.
    Returns:
    - torch.optim.lr_scheduler.LambdaLR: Configured scheduler.
    Raises:
    - ValueError: The scheduler name resolves to an unsupported
      callable.
    """

    # get scheduler name
    scheduler_name = cfg["scheduler"]["name"]
    # check feasibility
    if not callable(eval(scheduler_name)):
        raise ValueError("Unknown Scheduler: {}".format(scheduler_name))

    # match
    match scheduler_name:
        case _ if scheduler_name in ["cosine_annealing", "polynomial"]:
            lr_scheduler = eval(scheduler_name)(
                optimizer,
                num_step = num_step, 
                epochs = cfg["basic"]["epochs"],
                warm_up = cfg["scheduler"]["warm_up"],
                warm_up_epochs = cfg["scheduler"]["warm_up_epochs"],
            )
        case _ if scheduler_name in ["step"]:
            lr_scheduler = eval(scheduler_name)(
                optimizer, 
                num_step = num_step, 
                epochs = cfg["basic"]["epochs"],
                n_interval = cfg["scheduler"]["n_interval"],
                gamma = cfg["scheduler"]["gamma"],
                warm_up = cfg["scheduler"]["warm_up"],
                warm_up_epochs = cfg["scheduler"]["warm_up_epochs"],
            )
        case _:
            raise ValueError(f"Unknown Scheduler: {scheduler_name}")
    
    # return
    return lr_scheduler