# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the dataset loader for Metropolis-CY classification 
tasks.
"""

import os
import json
import torch
import cv2 as cv
import numpy as np

from torch.utils.data import Dataset
from deepvision.transform import classification as tr_cls


# ----------------------------------------------------------------------- #
# create dataset
class metropolis_cy_classification(Dataset):
    """Load images and construction-year classes."""

    def __init__(self, cfg, stage = "train"):
        """
        Load sample paths, labels and stage transforms.
        Args:
        - cfg (dict): Task configuration with dataset settings.
        - stage (str): Dataset split, "train" or "valid".
        """
        super(metropolis_cy_classification, self).__init__()

        # initialize
        self.image_path = []
        self.label_mark = []
        # get local configuration
        cfg_local = cfg["dataset"]["metropolis_cy"]
        
        # get dataset directory
        image_dir = cfg_local["structure"]["target"]["image_dir"]
        label_dir = cfg_local["structure"]["target"]["label_dir"]
        # load the task
        fp_jsn = os.path.join(label_dir, stage + ".json")
        task = json.load(open(fp_jsn, "r"))
        key = [i for k, v in task.items() for i in v]
        val = [k for k, v in task.items() for i in v]
        # load the data
        for (k, v) in zip(key, val):
            m = cfg_local["structure"]["source"]["map_service"]
            f = os.path.join(image_dir, m, k + ".png")
            self.image_path.append(f)
            self.label_mark.append(list(task.keys()).index(v))
        
        # set the transforms
        self.transforms = tr_cls.transform_pipeline(cfg_local, stage)

    def __len__(self):
        """Return the number of samples."""
        return len(self.image_path)
    
    def __getitem__(self, idx):
        """Read and transform one sample."""
        # image
        image = cv.imread(self.image_path[idx], cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)  # BGR -> RGB
        image = self.transforms(image)
        # label
        label = self.label_mark[idx]
        label = torch.as_tensor(np.array(label), dtype = torch.int64)
        # return
        return image, label
    
    @staticmethod
    def collate_fn(batch):
        """Stack samples into a training batch."""
        images, labels = tuple(zip(*batch))
        images = torch.stack(images, dim = 0)
        labels = torch.stack(labels, dim = 0)
        return images, labels