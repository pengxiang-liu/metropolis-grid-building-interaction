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
from deepvision.operation import GroupedBatchSampler


# ----------------------------------------------------------------------- #
# create the dataloader
def create_dataloader(cfg):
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
    
    # whether to sample images with similar aspect ratios to form a batch
    # if so, the GPU memory usage will be reduced (default: -1)
    if "aspect_ratio_group_factor" in cfg["basic"] and \
        cfg["basic"]["aspect_ratio_group_factor"] >= 0:
        batch_sampler = GroupedBatchSampler(
            dataset = dataset["train"], 
            aspect_ratios = cfg["basic"]["aspect_ratio_group_factor"], 
            batch_size = cfg["basic"]["batch_size"]
        )
        keywords = {"batch_sampler": batch_sampler}
    else:
        keywords = {
            "batch_size": cfg["basic"]["batch_size"], 
            "shuffle": True
        }
    
    # create the train dataloader
    train_data_loader = DataLoader(
        dataset = dataset["train"],
        num_workers = cfg["basic"]["num_workers"],
        pin_memory = True,
        collate_fn = pool["train"][0].collate_fn,
        **keywords
    )
    # create the valid dataloader
    valid_data_loader = DataLoader(
        dataset = dataset["valid"],
        num_workers = cfg["basic"]["num_workers"],
        pin_memory = True,
        collate_fn = pool["valid"][0].collate_fn,
        batch_size = 1
    )

    # return the dataloader
    return train_data_loader, valid_data_loader