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

from .loss_classification import (
    binary_cross_entropy_with_logits_loss,
    cross_entropy_loss,
)
from .loss_combination import mubex_loss, reconstruction_loss
from .loss_regression import mean_squared_error_loss


_LOSS_FUNCTIONS = {
    "mean_squared_error_loss": mean_squared_error_loss,
    "binary_cross_entropy_with_logits_loss": binary_cross_entropy_with_logits_loss,
    "cross_entropy_loss": cross_entropy_loss,
    "reconstruction_loss": reconstruction_loss,
    "mubex_loss": mubex_loss,
}


# ----------------------------------------------------------------------- #
# loss function
def create_loss_function(cfg):
    """
    Create a loss function from the configured criteria.
    Args:
    - cfg (dict): Task configuration with loss criterion names.
    Returns:
    - callable or None: Combined loss function, or None for no
      criteria.
    Raises:
    - ValueError: A configured criterion name is unknown.
    """

    criterion_names = cfg["loss"]["criterion"]
    if len(criterion_names) == 0:
        return None

    criteria = []
    for name in criterion_names:
        try:
            criteria.append(_LOSS_FUNCTIONS[name])
        except KeyError:
            raise ValueError(f"Unknown loss criterion: {name}") from None

    # ----------------------------------------------------------------------- #
    # Sum the configured losses for one batch.
    def loss_func(output, target):
        """Sum the configured losses for one batch."""
        total_loss = 0
        for criterion in criteria:
            total_loss += criterion(cfg, output, target)
        return total_loss

    return loss_func
