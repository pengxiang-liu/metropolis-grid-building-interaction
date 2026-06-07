# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the loss function specific for the MUBEX model, where 
the loss is calculated by weighting the original loss with the learnable 
log variances.
"""

import torch
from torch.nn import MSELoss, CrossEntropyLoss


# ----------------------------------------------------------------------- #
# create the MUBEX loss function
def mubex_loss(cfg, output, target):

    # get the log_vars
    log_vars = output["log_vars"]

    # calculate the original loss
    ut_loss = CrossEntropyLoss()(output["ut"], target["ut"])
    cy_loss = CrossEntropyLoss()(output["cy"], target["cy"])
    ht_loss = MSELoss()(output["ht"], target["ht"])
    es_loss = MSELoss()(output["es"], target["es"])

    # calculate the weighted loss
    weighted_loss = {
        "ut": torch.exp(-log_vars[0]) * ut_loss + log_vars[0],
        "cy": torch.exp(-log_vars[1]) * cy_loss + log_vars[1],
        "ht": torch.exp(-log_vars[2]) * ht_loss / 2 + log_vars[2],
        "es": torch.exp(-log_vars[3]) * es_loss / 2 + log_vars[3]
    }

    # sum the total loss
    total_loss = 0
    for key in weighted_loss:
        total_loss += weighted_loss[key]
    
    # return the total loss
    return total_loss