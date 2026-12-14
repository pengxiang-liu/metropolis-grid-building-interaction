# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Identify and correct anomalies in building energy consumption data.
"""

import os
import sqlite3
import numpy as np
import pandas as pd

from contextlib import closing
from pathlib import Path

LOAD_ANOMALY_SETTINGS = {"annual_mwh": 1e6, "intensity_multiple": 5.0}
HEIGHT_LIMIT_SETTINGS = {"min_area": 10000, "max_height": 36}


# ----------------------------------------------------------------------- #
# determine load corrections after applying the height limit
def detect_load_anomalies(fp_inf, df_bld, reference):
    """Return UID factors and a report using a fixed median per use type.

    Intensity is annual kWh per m3 of footprint area * capped height.
    Only candidates need hourly reconstruction; annual expert sums suffice
    for the median. Load anomaly corrections never feed back into this baseline.
    Reported loads before/after anomaly correction both include height limits.
    """
    areas = pd.to_numeric(df_bld.set_index("uid")["area"], errors = "coerce")
    invalid = ~np.isfinite(areas) | (areas <= 0)
    if invalid.any():
        raise ValueError(f"Invalid building area for {areas[invalid].index[0]}.")
    annual = {
        group: cluster["load"]["typical"].sum(axis = 1, dtype = float)
        for group, cluster in reference.items()
    }
    rows = []
    with closing(sqlite3.connect(
        Path(fp_inf).resolve().as_uri() + "?mode=ro", uri = True
    )) as connection:
        for uid, ut, cy, ht, group, weights, fov in connection.execute(
            "SELECT uid, ut, cy, ht, expert_group, wt, fov_scale FROM building"
        ):
            if uid not in areas.index:
                continue
            if (group not in reference or len(weights) != 40 or
                len(reference[group]["uid"]) != 10 or
                not np.isfinite(ht) or ht <= 0 or
                not np.isfinite(fov) or fov <= 0):
                raise ValueError(f"Invalid building parameters for {uid}.")
            wt = np.frombuffer(weights, dtype = "<f4")
            if not np.all(np.isfinite(wt)) or np.any(wt < 0):
                raise ValueError(f"Invalid building weights for {uid}.")
            ht = limit_building_height(ht, float(areas[uid]))
            total = float(wt @ annual[group]) * ht * fov / 1e3
            volume = float(areas[uid]) * ht
            if not np.isfinite(total) or total < 0 or not np.isfinite(volume):
                raise ValueError(f"Invalid load data for {uid}.")
            rows.append((uid, ut, cy, total, volume))
    df = pd.DataFrame(rows, columns = [
        "uid", "ut", "cy", "annual_mwh", "volume"
    ]).set_index("uid").reindex(areas.index)
    if df["annual_mwh"].isna().any():
        uid = df.index[df["annual_mwh"].isna()][0]
        raise ValueError(f"Missing inference parameters for {uid}.")
    intensity = df["annual_mwh"] * 1e3 / df["volume"]
    median = intensity.groupby(df["ut"]).transform("median")
    invalid = ~np.isfinite(median) | (median <= 0)
    if invalid.any():
        raise ValueError(f"Invalid load intensity baseline for {df[invalid]['ut'].iloc[0]}.")
    annual_limit = LOAD_ANOMALY_SETTINGS["annual_mwh"]
    intensity_limit = median * LOAD_ANOMALY_SETTINGS["intensity_multiple"]
    candidates = df.index[(df["annual_mwh"] > annual_limit) &
                          (intensity > intensity_limit)]

    # refine candidates using the same float32 hourly mixture as the workers
    anomaly_factors, records = {}, []
    with closing(sqlite3.connect(
        Path(fp_inf).resolve().as_uri() + "?mode=ro", uri = True
    )) as connection:
        for uid in candidates:
            ht, group, weights, fov = connection.execute(
                "SELECT ht, expert_group, wt, fov_scale "
                "FROM building WHERE uid = ?", (uid,)
            ).fetchone()
            ht = limit_building_height(ht, float(areas[uid]))
            wt = np.frombuffer(weights, dtype = "<f4")
            loads = np.asarray(
                wt @ reference[group]["load"]["typical"], dtype = float
            ) * ht * fov / 1e3
            total = float(loads.sum())
            value = total * 1e3 / df.at[uid, "volume"]
            if not np.all(np.isfinite(loads)) or not np.isfinite(value):
                raise ValueError(f"Invalid load data for {uid}.")
            if total <= annual_limit or value <= intensity_limit[uid]:
                continue
            limit = intensity_limit[uid] * df.at[uid, "volume"] / 1e3
            factor = min(1.0, annual_limit / total, limit / total)
            anomaly_factors[uid] = factor
            records.append([
                uid, df.at[uid, "ut"], df.at[uid, "cy"], total,
                total * factor, value / median[uid], factor,
                "annual" if annual_limit <= limit else "intensity"
            ])
    anomalies = pd.DataFrame(records, columns = [
        "uid", "ut", "cy", "annual_before_mwh", "annual_after_mwh",
        "intensity_ratio", "scale_factor", "binding_limit"
    ])
    return anomaly_factors, anomalies


# ----------------------------------------------------------------------- #
# save a complete report, including its header when there are no anomalies
def save_load_anomalies(anomalies, fp_dmp):
    """Save outliers.csv in the supplied final output directory."""
    os.makedirs(fp_dmp, exist_ok = True)
    fp = os.path.join(fp_dmp, "outliers.csv")
    anomalies.to_csv(fp + ".tmp", index = False)
    os.replace(fp + ".tmp", fp)


# ----------------------------------------------------------------------- #
# temporarily cap large footprints to reduce podium height overestimation
def limit_building_height(ht, area):
    """Cap height in meters for footprints at or above the area limit in m2."""
    if area >= HEIGHT_LIMIT_SETTINGS["min_area"]:
        return min(ht, HEIGHT_LIMIT_SETTINGS["max_height"])
    return ht


# ----------------------------------------------------------------------- #
# order hourly operating modes around the typical load
def order_load_modes(loads, preferences):
    """
    Correct rare hourly load inversions in CEA simulations. These can arise 
    from limitations in CEA's handling of temperature, heating and cooling 
    season transitions, and ventilation.
    """
    if not {"efficient", "typical", "excessive"}.issubset(preferences):
        return
    typical = loads[:, preferences.index("typical")]
    efficient = loads[:, preferences.index("efficient")]
    excessive = loads[:, preferences.index("excessive")]
    np.minimum(efficient, typical, out = efficient)
    np.maximum(excessive, typical, out = excessive)
