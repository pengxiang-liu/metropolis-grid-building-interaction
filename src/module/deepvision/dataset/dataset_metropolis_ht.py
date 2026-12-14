# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the dataset loader for Metropolis-HT regression 
tasks.
"""

import os
import json
import torch
import cv2 as cv
import numpy as np

from torch.utils.data import Dataset
from deepvision.transform import classification as tr_reg


# ----------------------------------------------------------------------- #
# create dataset
class metropolis_ht_regression(Dataset):
    """Load images and building heights."""

    def __init__(self, cfg, stage = "train"):
        """
        Load sample paths, labels and stage transforms.
        Args:
        - cfg (dict): Task configuration with dataset settings.
        - stage (str): Dataset split, "train" or "valid".
        """
        super(metropolis_ht_regression, self).__init__()

        # initialize
        self.image_path = []
        self.label_text = []
        # get local configuration
        cfg_local = cfg["dataset"]["metropolis_ht"]

        # get dataset directory
        image_dir = cfg_local["structure"]["target"]["image_dir"]
        label_dir = cfg_local["structure"]["target"]["label_dir"]
        # load the task
        fp_jsn = os.path.join(label_dir, stage + ".json")
        task = json.load(open(fp_jsn, "r"))
        key = [k for i in task.values() for k, v in i.items()]
        val = [v for i in task.values() for k, v in i.items()]
        # load the data
        for (k, v) in zip(key, val):
            m = cfg_local["structure"]["source"]["map_service"]
            f = os.path.join(image_dir, m, k + ".png")
            self.image_path.append(f)
            self.label_text.append(v)
        
        # set the transforms
        self.transforms = tr_reg.transform_pipeline(cfg_local, stage)

    def __len__(self):
        """Return the number of samples."""
        return len(self.image_path)
    
    def __getitem__(self, idx):
        """Read and transform one sample."""
        # image
        image = cv.imread(self.image_path[idx], cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)  # BGR -> RGB
        image = self.transforms(image)  # apply the transforms
        # label
        label = [float(self.label_text[idx])]
        label = torch.as_tensor(label, dtype = torch.float32)
        # return
        return image, label
    
    @staticmethod
    def collate_fn(batch):
        """Stack samples into a training batch."""
        images, labels = tuple(zip(*batch))
        images = torch.stack(images, dim = 0)
        labels = torch.stack(labels, dim = 0)
        return images, labels