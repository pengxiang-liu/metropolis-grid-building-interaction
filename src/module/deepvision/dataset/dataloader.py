# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the dataset loader for the training of deep learning 
models.
"""

from .dataset_metropolis_cy import *
from .dataset_metropolis_es import *
from .dataset_metropolis_fp import *
from .dataset_metropolis_ht import *
from .dataset_metropolis_ut import *

from torch.utils.data import DataLoader, ConcatDataset


# ----------------------------------------------------------------------- #
# create the dataloader
def create_dataloader(cfg):
    """
    Build training and validation data loaders.
    Args:
    - cfg (dict): Dataset, task, batch size and worker settings.
    Returns:
    - tuple[DataLoader, DataLoader]: Shuffled training loader and
      validation loader with batch size 1.
    """
    # check the task and dataset format
    dataset = {}
    pool = {"train": [], "valid": []}
    for n in cfg["dataset"]:
        create_dataset_instance = eval(n + "_" + cfg["basic"]["task"])
        for stage in ["train", "valid"]:
            pool[stage].append(create_dataset_instance(cfg, stage))
    if len(cfg["dataset"]) == 1:
        dataset["train"] = pool["train"][0]
        dataset["valid"] = pool["valid"][0]
    else:
        dataset["train"] = ConcatDataset(pool["train"])
        dataset["valid"] = ConcatDataset(pool["valid"])
    
    # create the train dataloader
    train_data_loader = DataLoader(
        dataset = dataset["train"],
        num_workers = cfg["basic"]["num_workers"],
        persistent_workers = cfg["basic"]["num_workers"] > 0,
        pin_memory = True,
        collate_fn = pool["train"][0].collate_fn,
        batch_size = cfg["basic"]["batch_size"],
        shuffle = True
    )
    # create the valid dataloader
    valid_data_loader = DataLoader(
        dataset = dataset["valid"],
        num_workers = cfg["basic"]["num_workers"],
        persistent_workers = cfg["basic"]["num_workers"] > 0,
        pin_memory = True,
        collate_fn = pool["valid"][0].collate_fn,
        batch_size = 1
    )

    # return the dataloader
    return train_data_loader, valid_data_loader
