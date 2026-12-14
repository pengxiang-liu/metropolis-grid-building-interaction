# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines combined loss functions for neural network training.
"""

import torch
from torch.nn import CrossEntropyLoss, MSELoss


# ----------------------------------------------------------------------- #
# create the reconstruction loss function
def reconstruction_loss(cfg, output, target):
    """
    Combine reconstruction error and latent KL penalty.
    Args:
    - cfg (dict): Task configuration retained for the loss factory
      interface.
    - output: Decoded tensor and KL penalty under "decode" and "aux".
    - target (torch.Tensor): Original images to reconstruct.
    Returns:
    - torch.Tensor: Combined scalar loss.
    Raises:
    - TypeError: The output is not a dictionary.
    """

    # ----------------------------------------------------------------------- #
    # Compute the loss for one prediction tensor.
    def calculate_loss(output, target):
        """Compute the loss for one prediction tensor."""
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


# ----------------------------------------------------------------------- #
# create the MUBEX loss function
def mubex_loss(cfg, output, target):
    """
    Weight building attribute and energy losses by uncertainty.
    Args:
    - cfg (dict): Task configuration retained for the loss factory
      interface.
    - output: Predictions under ut, cy, ht and es, plus log_vars.
    - target (dict): Ground-truth tensors under ut, cy, ht and es.
    Returns:
    - torch.Tensor: Combined scalar loss.
    """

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
