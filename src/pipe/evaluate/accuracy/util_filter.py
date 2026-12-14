# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

import numpy as np


# ----------------------------------------------------------------------- #
# filter outliers based on y/x percentiles and the residuals of a linear fit
def filter_linear_outliers(df, x_col, y_col, pct = (15, 85), thr = 2.0):

    df = filter_ratio_outliers(df, x_col, y_col, pct = pct)
    df = filter_trend_outliers(df, x_col, y_col, thr = thr)
    return df


# ----------------------------------------------------------------------- #
# retain the requested percentile interval of y/x
def filter_ratio_outliers(df, x_col, y_col, pct = (10, 90)):

    lo, hi = pct
    if not 0 <= lo <= hi <= 100:
        raise ValueError("pct must satisfy 0 <= pct[0] <= pct[1] <= 100.")

    x = df[x_col].to_numpy(dtype = float, na_value = np.nan)
    y = df[y_col].to_numpy(dtype = float, na_value = np.nan)
    with np.errstate(divide = "ignore", invalid = "ignore", over = "ignore"):
        ratios = y / x
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(ratios)
    valid_rows = df.loc[valid]
    ratios = ratios[valid]
    if ratios.size < 3:
        return valid_rows

    lower, upper = np.percentile(ratios, pct)
    in_range = (ratios >= lower) & (ratios <= upper)
    return valid_rows.loc[in_range]


# ----------------------------------------------------------------------- #
# filter outliers based on the residuals of a linear fit
def filter_trend_outliers(df, x_col, y_col, thr = 1.5):

    x = df[x_col].to_numpy(dtype = float, na_value = np.nan)
    y = df[y_col].to_numpy(dtype = float, na_value = np.nan)
    valid = np.isfinite(x) & np.isfinite(y)
    valid_rows = df.loc[valid]
    x, y = x[valid], y[valid]
    if x.size < 3 or x.min() == x.max():
        return valid_rows

    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (slope * x + intercept)
    deviations = np.abs(residuals - np.median(residuals))
    mad = np.median(deviations)
    # account for floating-point roundoff when the MAD is near zero
    tolerance = 1e-12 * max(1, np.max(np.abs(y)))
    cutoff = max(thr * 1.4826 * mad, tolerance)
    return valid_rows.loc[deviations <= cutoff]
