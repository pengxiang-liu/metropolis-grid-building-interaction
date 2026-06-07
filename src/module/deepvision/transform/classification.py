# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the transform methods for image classification
"""

import torch
import random
import numpy as np

from PIL import Image
from typing import List, Union
from torchvision.transforms import functional as F
from torchvision.transforms import transforms as T


# ----------------------------------------------------------------------- #
# convert to tensor
class cvt_to_tensor(object):
    # initialize
    def __init__(self, method):
        self.method = method
    # call
    def __call__(self, img):
        if self.method == "to_tensor":
            img = F.to_tensor(img)
        if self.method == "as_tensor":
            img = torch.as_tensor(np.array(img), dtype = torch.int64)
        return img


# ----------------------------------------------------------------------- #
# normalize
class normalize(object):
    # initialize
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
    # call
    def __call__(self, img):
        img = F.normalize(img, mean = self.mean, std = self.std)
        return img


# ----------------------------------------------------------------------- #
# resize
class resize(object):
    # initialize
    def __init__(self, size, interpolation = "bilinear"):
        self.size = size if isinstance(size, list) else [size, size]
        self.interpolation = {
            "bilinear": T.InterpolationMode.BILINEAR,
            "nearest": T.InterpolationMode.NEAREST,
            "bicubic": T.InterpolationMode.BICUBIC,
        }[interpolation]
    # call
    def __call__(self, img):
        img = F.resize(img, self.size, self.interpolation)
        return img


# ----------------------------------------------------------------------- #
# center crop
class center_crop(object):
    # initialize
    def __init__(self, size):
        self.size = size if isinstance(size, list) else [size, size]
    # call
    def __call__(self, img):
        img = F.center_crop(img, self.size)
        return img


# ----------------------------------------------------------------------- #
# random resize
class random_resize(object):
    # initialize
    def __init__(self, size, scale, interpolation = "bilinear"):
        self.min_size = int(size * scale[0])
        self.max_size = int(size * scale[1])
        self.interpolation = {
            "bilinear": T.InterpolationMode.BILINEAR,
            "nearest": T.InterpolationMode.NEAREST,
            "bicubic": T.InterpolationMode.BICUBIC,
        }[interpolation]
    # call
    def __call__(self, img):
        size = random.randint(self.min_size, self.max_size)
        img = F.resize(img, [size, size], self.interpolation)
        return img


# ----------------------------------------------------------------------- #
# random crop
class random_crop(object):
    # initialize
    def __init__(self, size, fill = 0):
        self.size = size
        self.fill = fill
    # call
    def __call__(self, img):
        img = self.pad_if_smaller(img, fill = self.fill)
        parameters = T.RandomCrop.get_params(img, (self.size, self.size))
        img = F.crop(img, *parameters)
        return img
    # pad if smaller
    def pad_if_smaller(self, img, fill = 0):
        # if the minimum size of the img is less than the given size, 
        # padding is performed with the value fill
        if isinstance(img, torch.Tensor):
            ow, oh = img.size()[-2:]
        if isinstance(img, Image.Image):
            ow, oh = img.size
        if min(ow, oh) < self.size:
            ow, oh = img.size
            pad_h = self.size - oh if oh < self.size else 0
            pad_w = self.size - ow if ow < self.size else 0
            img = F.pad(img, [0, 0, pad_w, pad_h], fill = fill)
        return img


# ----------------------------------------------------------------------- #
# random horizontal flip
class random_horizontal_flip(object):
    # initialize
    def __init__(self, p):
        self.p = p
    # call
    def __call__(self, img):
        if random.random() < self.p:
            img = F.hflip(img)
        return img


# ----------------------------------------------------------------------- #
# random vertical flip
class random_vertical_flip(object):
    # initialize
    def __init__(self, p):
        self.p = p
    # call
    def __call__(self, img):
        if random.random() < self.p:
            img = F.vflip(img)
        return img


# ----------------------------------------------------------------------- #
# compose
class compose(object):
    # initialize
    def __init__(self, transforms):
        self.transforms = transforms
    # call
    def __call__(self, img):
        for transforms in self.transforms:
            img = transforms(img)
        return img


# ----------------------------------------------------------------------- #
# transform pipeline
class transform_pipeline(object):
    # initialize
    def __init__(self, cfg_local, stage):
        # get the configuration
        transforms = []
        for func, para in cfg_local["transforms_" + stage].items():
            if isinstance(para, dict):
                transforms.append(eval(func)(**para))
            if isinstance(para, bool) and para is True:
                transforms.append(eval(func)())
        # compose the transforms
        self.transforms = compose(transforms)
    # call
    def __call__(self, image):
        return self.transforms(image)