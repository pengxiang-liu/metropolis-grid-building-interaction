# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the distributed operation for the PyTorch distributed 
training.
"""

import torch.distributed as dist


# ----------------------------------------------------------------------- #
# Run all_gather on arbitrary picklable data (not necessarily tensors)
def all_gather(data):
    """
    Args:
        data: any picklable object
    Returns:
        list[data]: list of data gathered from each rank
    """
    world_size = get_world_size()  # number of processes
    if world_size == 1:
        return [data]
    data_list = [None] * world_size
    dist.all_gather_object(data_list, data)
    return data_list


# ----------------------------------------------------------------------- #
def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


# ----------------------------------------------------------------------- #
def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()