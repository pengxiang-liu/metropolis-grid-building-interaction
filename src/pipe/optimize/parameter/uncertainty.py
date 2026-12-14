# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines annual load and renewable uncertainty scenarios.
"""

import os
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------- #
# read and validate an annual uncertainty table
def read_uncertainty(config, args, name):
    fp = os.path.join(config.get("path", "data"), args.city,
                      "optimization", f"uncertain_{name}.csv")
    df = pd.read_csv(fp, index_col = 0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    index = pd.date_range("2025-01-01", periods = 8760, freq = "h")
    typical = "typical" if name == "load" else "TMY"
    if (df.shape != (8760, args.sce_total)
            or not df.index.equals(index)
            or df.columns[0] != typical
            or not np.isfinite(df.to_numpy(dtype = float)).all()):
        raise ValueError(f"Invalid annual {name} uncertainty: {fp}")
    return df


# ----------------------------------------------------------------------- #
# define the uncertainty scenarios
def define_uncertainty(config, args):

    # get the arguments
    sce_extra = args.sce_total - 1
    if not 0 <= sce_extra <= 15:
        raise ValueError("Total number of scenarios must be between 1 and 16.")

    # set the path and annual index
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dmp = os.path.join(fp_dir, "optimization")
    os.makedirs(fp_dmp, exist_ok = True)
    index = pd.date_range("2025-01-01", periods = 8760, freq = "h")

    # sample complete annual residual curves for load uncertainty
    df = pd.DataFrame(index = index)
    if sce_extra:
        fp = os.path.join(fp_dir, "estimation", "aggregation", "residual",
                          "residual_GRID.csv")
        df = pd.read_csv(fp)
        if len(df) != len(index):
            raise ValueError(f"Invalid annual load residuals: {fp}")
        valid = np.isfinite(df.to_numpy()).all(axis = 0)
        df = df.loc[:, valid & (df.abs().mean() <= 0.05)]
        if df.shape[1] < sce_extra:
            raise ValueError(
                f"Fewer than {sce_extra} eligible load residual curves: {fp}"
            )
        df = df.sample(n = sce_extra, axis = 1, random_state = 0)
        df.columns = [f"L{i}" for i in range(1, sce_extra + 1)]
    df.insert(0, "typical", 0)
    df.index = index
    df.to_csv(os.path.join(fp_dmp, "uncertain_load.csv"),
              index_label = "time")

    # load renewable curves and select midpoints of equal-width year intervals
    renewable = {}
    for name in ["pv", "wt"]:
        fp = os.path.join(fp_dir, "preparation", "renewable",
                          f"output_of_{name}.csv")
        renewable[name] = pd.read_csv(fp, index_col = 0)
    columns = ["TMY"]
    if sce_extra:
        years = sorted({int(y) for df in renewable.values()
                        for y in df.columns if y.isdigit()})
        if len(years) < 15:
            raise ValueError(f"Fewer than 15 years of renewable output: {args.city}")
        years = [str(y) for y in range(years[-1] - 14, years[-1] + 1)]
        for name, df in renewable.items():
            if not set(years).issubset(df.columns):
                raise ValueError(f"Incomplete 15-year {name} output: {args.city}")
        columns += [years[(2 * k + 1) * 15 // (2 * sce_extra)]
                    for k in range(sce_extra)]
    for name, df in renewable.items():
        df = df[columns]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.sort_index()
        if (not df.index.equals(index)
                or not np.isfinite(df.to_numpy()).all()):
            raise ValueError(f"Invalid annual {name} output: {args.city}")
        df.to_csv(os.path.join(fp_dmp, f"uncertain_{name}.csv"),
                  index_label = "time")
