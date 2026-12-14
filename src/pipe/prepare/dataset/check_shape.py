# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script checks building shapes before dataset sampling.
"""

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------- #
# check the building shape
def check_building_shape(df, min_fill_ratio = 0.1, max_aspect_ratio = 10):
    """
    Return an index-aligned mask for plausible building footprints.

    Approximate ground-level bounding-box area with the EPSG:3857
    correction: bbox_height * bbox_width * cos(lat)^2.

    Args:
    - df (pd.DataFrame): Building data with bbox_height, bbox_width,
      area and lat (degrees).
    - min_fill_ratio (float): Minimum building-to-bounding-box area ratio.
    - max_aspect_ratio (float): Maximum long-to-short bounding-box ratio.

    Returns:
    - pd.Series: Boolean mask aligned with df.index. Non-finite values,
      non-positive areas/dimensions and |lat| >= 90 are rejected.
    """

    # get the numeric shape parameters
    shape_info = df[["bbox_height", "bbox_width", "area", "lat"]].apply(
        pd.to_numeric, errors = "coerce"
    ).astype(float)

    # exclude invalid parameters before calculating ratios
    valid = np.isfinite(shape_info).all(axis = 1)
    valid &= shape_info["lat"].abs() < 90
    valid &= (shape_info[["bbox_height", "bbox_width", "area"]] > 0).all(
        axis = 1
    )
    shape_info = shape_info.where(valid, axis = 0)
    height = shape_info["bbox_height"]
    width = shape_info["bbox_width"]
    area = shape_info["area"]
    latitude = shape_info["lat"]

    # correct the bounding-box area for EPSG:3857 distortion
    area_scale = np.cos(np.deg2rad(latitude)) ** 2
    bbox_area = height * width * area_scale
    fill_ratio = area / bbox_area
    aspect_ratio = np.maximum(height, width) / np.minimum(height, width)
    return (
        valid & (fill_ratio >= min_fill_ratio) &
        (aspect_ratio <= max_aspect_ratio)
    )
