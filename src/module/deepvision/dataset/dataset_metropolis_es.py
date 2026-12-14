# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the dataset loader for Metropolis-ES regression 
tasks.
"""

import os
import json
import torch
import cv2 as cv
import numpy as np
import pandas as pd

from torch.utils.data import Dataset
from deepvision.transform import classification as tr_reg


# ----------------------------------------------------------------------- #
# create dataset
class metropolis_es_regression(Dataset):
    """Load images and building attributes and energy profiles."""

    def __init__(self, cfg, stage = "train"):
        """
        Load sample paths, labels and stage transforms.
        Args:
        - cfg (dict): Task configuration with dataset settings.
        - stage (str): Dataset split, "train" or "valid".
        """
        super(metropolis_es_regression, self).__init__()

        # initialize
        self.input_data = {"image": [], "shape": []}
        self.extra_data = {"refer": []}
        self.label_data = {"ut": [], "cy": [], "ht": [], "es": []}

        # get local configuration
        cfg_local = cfg["dataset"]["metropolis_es"]

        # profile
        self.profile = {"ut": [], "cy": []}
        for k in self.profile.keys():
            fp = cfg_local["structure"]["source"]["profile_" + k]
            df = pd.read_csv(fp, dtype = str)
            df = df[cfg_local["structure"]["source"]["city"]]
            self.profile[k] = sorted(list(set(df.values)))
            if "unknown" in self.profile[k]:
                self.profile[k].remove("unknown")
        
        # specify the directory
        annot_dir = cfg_local["structure"]["target"]["annot_dir"]
        image_dir = cfg_local["structure"]["target"]["image_dir"]
        shape_dir = cfg_local["structure"]["target"]["shape_dir"]
        refer_dir = cfg_local["structure"]["target"]["refer_dir"]
        usage_dir = cfg_local["structure"]["target"]["usage_dir"]

        # load the reference
        with open(os.path.join(refer_dir, "reference.json"), "r") as f:
            info = json.load(f)
        refer = []
        for i, cluster in info.items():
            fp = os.path.join(refer_dir, f"expert_{cluster['ind']}.npz")
            result = np.load(fp, allow_pickle = True)
            vector = result["typical"].item()
            refer.append(np.hstack((vector["grid"], vector["fuel"])))
        self.extra_data["refer"] = torch.as_tensor(
            np.array(refer), dtype = torch.float32
        )

        # load the task
        with open(os.path.join(annot_dir, stage + ".json"), "r") as f:
            task = json.load(f)
        # load the data
        for uid, attr in task.items():
            fp_img = os.path.join(image_dir, uid + ".png")
            fp_shp = os.path.join(shape_dir, uid + ".png")
            fp_csv = os.path.join(usage_dir, uid, "typical_scaled.csv")
            df_csv = pd.read_csv(fp_csv, index_col = 0)
            self.input_data["image"].append(fp_img)
            self.input_data["shape"].append(fp_shp)
            self.label_data["ut"].append(attr["use_type"])
            self.label_data["cy"].append(attr["construction_year"])
            self.label_data["ht"].append(attr["height"])
            self.label_data["es"].append(
                df_csv[["GRID", "FUEL"]].values.T.flatten() / attr["height"]
            )
        
        # set the transforms
        self.transforms = tr_reg.transform_pipeline(cfg_local, stage)

    def __len__(self):
        """Return the number of samples."""
        return len(self.input_data["image"])
    
    def __getitem__(self, idx):
        """Read and transform one sample."""
        
        # input data (image)
        fp_image = self.input_data["image"][idx]
        image = cv.imread(fp_image, cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)  # BGR -> RGB
        image = self.transforms(image)  # apply the transforms
        # input data (shape)
        fp_shape = self.input_data["shape"][idx]
        shape = cv.imread(fp_shape, cv.IMREAD_COLOR)
        shape = cv.cvtColor(shape, cv.COLOR_BGR2RGB)
        shape = self.transforms(shape)  # apply the transforms
        
        # label data (use_type)
        ut_value = self.label_data["ut"][idx]
        ut = self.profile["ut"].index(ut_value)
        ut = torch.as_tensor(ut, dtype = torch.int64)
        # label data (construction_year)
        cy_value = self.label_data["cy"][idx]
        cy = self.profile["cy"].index(cy_value)
        cy = torch.as_tensor(cy, dtype = torch.int64)
        # label data (height)
        ht_value = self.label_data["ht"][idx]
        ht = [ht_value]
        ht = torch.as_tensor(ht, dtype = torch.float32)
        # label data (energy use)
        es_value = self.label_data["es"][idx]
        es = es_value.tolist()
        es = torch.as_tensor(es, dtype = torch.float32)

        # return the data
        return image, shape, ut, cy, ht, es
    
    @staticmethod
    def collate_fn(batch):
        """Stack samples into a training batch."""
        images, shapes, uts, cys, hts, ess = tuple(zip(*batch))
        images = torch.stack(images, dim = 0)
        shapes = torch.stack(shapes, dim = 0)
        uts = torch.stack(uts, dim = 0)
        cys = torch.stack(cys, dim = 0)
        hts = torch.stack(hts, dim = 0)
        ess = torch.stack(ess, dim = 0)
        # return the data
        inputs = {"image": images, "shape": shapes}
        labels = {"ut": uts, "cy": cys, "ht": hts, "es": ess}
        return inputs, labels
