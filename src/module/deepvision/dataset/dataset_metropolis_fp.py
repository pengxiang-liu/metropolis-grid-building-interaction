# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the dataset loader for Metropolis-FP reconstruction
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
class metropolis_fp_regression(Dataset):
    """Load images and footprint reconstruction targets."""

    def __init__(self, cfg, stage = "train"):
        """
        Load sample paths, labels and stage transforms.
        Args:
        - cfg (dict): Task configuration with dataset settings.
        - stage (str): Dataset split, "train" or "valid".
        """
        super(metropolis_fp_regression, self).__init__()

        # initialize
        self.image_path = []
        # get local configuration
        cfg_local = cfg["dataset"]["metropolis_fp"]
        
        # get dataset directory
        image_dir = cfg_local["structure"]["target"]["image_dir"]
        label_dir = cfg_local["structure"]["target"]["label_dir"]
        # load the task
        with open(os.path.join(label_dir, stage + ".json"), "r") as f:
            task = json.load(f)
        keys = list(task.keys())
        # load the data
        for k in keys:
            m = cfg_local["structure"]["source"]["map_feature"]
            f = os.path.join(image_dir, m, k + ".png")
            self.image_path.append(f)
        
        # set the transforms
        self.transforms = tr_reg.transform_pipeline(cfg_local, stage)

    def __len__(self):
        """Return the number of samples."""
        return len(self.image_path)
    
    def __getitem__(self, idx):
        """Read and transform one sample."""
        # image
        image = cv.imread(self.image_path[idx], cv.IMREAD_GRAYSCALE)
        image = self.transforms(image)  # apply the transforms
        # return
        return image, image
    
    @staticmethod
    def collate_fn(batch):
        """Stack samples into a training batch."""
        images, labels = tuple(zip(*batch))
        images = torch.stack(images, dim = 0)
        labels = torch.stack(labels, dim = 0)
        return images, labels
