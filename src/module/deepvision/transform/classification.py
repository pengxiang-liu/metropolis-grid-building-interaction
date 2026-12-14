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
    """Convert an image to a tensor."""

    # initialize
    def __init__(self, method):
        """
        Store the transform settings.
        Args:
        - method (str): "to_tensor" for scaled floats or "as_tensor" for
          int64.
        """
        self.method = method
    # call
    def __call__(self, img):
        """Convert an image to a tensor."""
        if self.method == "to_tensor":
            img = F.to_tensor(img)
        if self.method == "as_tensor":
            img = torch.as_tensor(np.array(img), dtype = torch.int64)
        return img


# ----------------------------------------------------------------------- #
# normalize
class normalize(object):
    """Normalize image tensor channels."""

    # initialize
    def __init__(self, mean, std):
        """
        Store the transform settings.
        Args:
        - mean (list): Mean for each channel.
        - std (list): Standard deviation for each channel.
        """
        self.mean = mean
        self.std = std
    # call
    def __call__(self, img):
        """Normalize image tensor channels."""
        img = F.normalize(img, mean = self.mean, std = self.std)
        return img


# ----------------------------------------------------------------------- #
# resize
class resize(object):
    """Resize an image to the requested dimensions."""

    # initialize
    def __init__(self, size, interpolation = "bilinear"):
        """
        Store the transform settings.
        Args:
        - size (int or list): Square size or height and width.
        - interpolation (str): "bilinear", "nearest" or "bicubic".
        """
        self.size = size if isinstance(size, list) else [size, size]
        self.interpolation = {
            "bilinear": T.InterpolationMode.BILINEAR,
            "nearest": T.InterpolationMode.NEAREST,
            "bicubic": T.InterpolationMode.BICUBIC,
        }[interpolation]
    # call
    def __call__(self, img):
        """Resize an image to the requested dimensions."""
        img = F.resize(img, self.size, self.interpolation)
        return img


# ----------------------------------------------------------------------- #
# center crop
class center_crop(object):
    """Crop the center of an image."""

    # initialize
    def __init__(self, size):
        """
        Store the transform settings.
        Args:
        - size (int or list): Square size or crop height and width.
        """
        self.size = size if isinstance(size, list) else [size, size]
    # call
    def __call__(self, img):
        """Crop the center of an image."""
        img = F.center_crop(img, self.size)
        return img


# ----------------------------------------------------------------------- #
# random resize
class random_resize(object):
    """Resize an image to a randomly selected square size."""

    # initialize
    def __init__(self, size, scale, interpolation = "bilinear"):
        """
        Store the transform settings.
        Args:
        - size (int): Base image size.
        - scale (list): Minimum and maximum size multipliers.
        - interpolation (str): "bilinear", "nearest" or "bicubic".
        """
        self.min_size = int(size * scale[0])
        self.max_size = int(size * scale[1])
        self.interpolation = {
            "bilinear": T.InterpolationMode.BILINEAR,
            "nearest": T.InterpolationMode.NEAREST,
            "bicubic": T.InterpolationMode.BICUBIC,
        }[interpolation]
    # call
    def __call__(self, img):
        """Resize an image to a randomly selected square size."""
        size = random.randint(self.min_size, self.max_size)
        img = F.resize(img, [size, size], self.interpolation)
        return img


# ----------------------------------------------------------------------- #
# random crop
class random_crop(object):
    """Pad if needed and crop a random square region."""

    # initialize
    def __init__(self, size, fill = 0):
        """
        Store the transform settings.
        Args:
        - size (int): Side length of the crop.
        - fill (int): Padding value.
        """
        self.size = size
        self.fill = fill
    # call
    def __call__(self, img):
        """Pad if needed and crop a random square region."""
        img = self.pad_if_smaller(img, fill = self.fill)
        parameters = T.RandomCrop.get_params(img, (self.size, self.size))
        img = F.crop(img, *parameters)
        return img
    # pad if smaller
    def pad_if_smaller(self, img, fill = 0):
        """Pad the right and bottom edges to reach the crop size."""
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
    """Flip an image horizontally with a given probability."""

    # initialize
    def __init__(self, p):
        """
        Store the transform settings.
        Args:
        - p (float): Probability of flipping the image.
        """
        self.p = p
    # call
    def __call__(self, img):
        """Flip an image horizontally with a given probability."""
        if random.random() < self.p:
            img = F.hflip(img)
        return img


# ----------------------------------------------------------------------- #
# random vertical flip
class random_vertical_flip(object):
    """Flip an image vertically with a given probability."""

    # initialize
    def __init__(self, p):
        """
        Store the transform settings.
        Args:
        - p (float): Probability of flipping the image.
        """
        self.p = p
    # call
    def __call__(self, img):
        """Flip an image vertically with a given probability."""
        if random.random() < self.p:
            img = F.vflip(img)
        return img


# ----------------------------------------------------------------------- #
# compose
class compose(object):
    """Apply image transforms in sequence."""

    # initialize
    def __init__(self, transforms):
        """
        Store the transform settings.
        Args:
        - transforms (list): Ordered image transform callables.
        """
        self.transforms = transforms
    # call
    def __call__(self, img):
        """Apply image transforms in sequence."""
        for transforms in self.transforms:
            img = transforms(img)
        return img


# ----------------------------------------------------------------------- #
# transform pipeline
class transform_pipeline(object):
    """Build and apply the transforms for a dataset split."""

    # initialize
    def __init__(self, cfg_local, stage):
        """
        Build the transforms configured for the selected split.
        Args:
        - cfg_local (dict): Dataset configuration with stage transform
          settings.
        - stage (str): Dataset split, "train" or "valid".
        """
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
        """Build and apply the transforms for a dataset split."""
        return self.transforms(image)
