# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script selects footprints, normalizes FOV loads and corrects 
inference expert weights.
"""

import os
import json
import math
import pyogrio

import geopandas as gpd
import numpy as np
import pandas as pd
from pathlib import Path
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError

GEOMETRY_CORRECTION_SETTINGS = {
    "min_side": 200, "max_fraction": 0.05,
    "slender_min_length": 100, "slender_min_ratio": 10
}
BUILDING_LAYER = "building_crs3857"
GEOMETRY_BATCH_SIZE = 1000


# ----------------------------------------------------------------------- #
# classify a footprint that has already been projected to local meters
def is_slender_footprint(geometry, min_length, min_ratio, uid):
    if (geometry is None or geometry.is_empty or
        geometry.geom_type not in ("Polygon", "MultiPolygon") or
        not geometry.is_valid):
        raise ValueError(f"Missing or invalid building footprint for {uid}.")
    rectangle = geometry.minimum_rotated_rectangle
    if rectangle.is_empty or rectangle.geom_type != "Polygon":
        raise ValueError(f"Degenerate building rectangle for {uid}.")
    coordinates = np.asarray(rectangle.exterior.coords, dtype = float)[:, :2]
    sides = np.linalg.norm(np.diff(coordinates, axis = 0), axis = 1)
    if not np.isfinite(sides).all() or (sides <= 0).any():
        raise ValueError(f"Degenerate building rectangle for {uid}.")
    length, width = float(sides.max()), float(sides.min())
    return length >= min_length and length / width >= min_ratio


# ----------------------------------------------------------------------- #
# select a city's local UTM CRS from the full preparation layer's bounds
def local_utm_crs(info):
    try:
        if not info.get("crs"):
            raise ValueError("Missing source CRS.")
        source = CRS.from_user_input(info["crs"])
        bounds = np.asarray(info["total_bounds"], dtype = float)
        if (bounds.shape != (4,) or not np.isfinite(bounds).all() or
            bounds[0] >= bounds[2] or bounds[1] >= bounds[3]):
            raise ValueError("Invalid layer bounds.")
        lon, lat = Transformer.from_crs(
            source, "EPSG:4326", always_xy = True
        ).transform((bounds[0] + bounds[2]) / 2,
                    (bounds[1] + bounds[3]) / 2)
        if (not np.isfinite([lon, lat]).all() or
            not -180 <= lon <= 180 or not -80 <= lat <= 84):
            raise ValueError("Layer center is outside the UTM range.")
        zone = min(60, max(1, math.floor((lon + 180) / 6) + 1))
        return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
    except (KeyError, TypeError, ValueError, ProjError) as error:
        raise ValueError("Invalid building layer CRS or bounds.") from error


# ----------------------------------------------------------------------- #
# read only the potential slender footprints, keeping FID and UID aligned
def load_slender_buildings(fp_bld, candidates, min_length, min_ratio):
    """Return qualifying UIDs without loading all city geometries into memory.

    candidates contains the existing parameter CSV's fid and uid fields.
    The source is the preparation GeoPackage, never a decorated output.
    """
    if (not np.isfinite([min_length, min_ratio]).all() or
        min_length <= 0 or min_ratio < 1):
        raise ValueError("Invalid slender building thresholds.")
    if not {"fid", "uid"}.issubset(candidates.columns):
        raise ValueError("Geometry candidates must include fid and uid.")
    if candidates.empty:
        return set()
    fids = pd.to_numeric(candidates["fid"], errors = "coerce")
    if (not np.isfinite(fids).all() or (fids < 0).any() or
        (fids != np.floor(fids)).any() or fids.duplicated().any() or
        candidates["uid"].isna().any() or candidates["uid"].eq("").any() or
        candidates["uid"].duplicated().any()):
        raise ValueError("Geometry candidates require unique, valid FIDs and UIDs.")
    candidates = candidates.copy()
    candidates["fid"] = fids.astype(np.int64)
    fp = Path(fp_bld).resolve().parent.parent / "geopackage" / "complex.gpkg"
    if not fp.is_file():
        raise ValueError(f"Missing building geometry GeoPackage: {fp}")
    try:
        info = pyogrio.read_info(fp, layer = BUILDING_LAYER)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot read building layer {BUILDING_LAYER}: {fp}") from error
    crs = local_utm_crs(info)
    slender = set()
    for start in range(0, len(candidates), GEOMETRY_BATCH_SIZE):
        batch = candidates.iloc[start:start + GEOMETRY_BATCH_SIZE]
        try:
            footprints = gpd.read_file(
                fp, layer = BUILDING_LAYER, columns = ["uid"],
                fids = batch["fid"].tolist(), fid_as_index = True,
                engine = "pyogrio"
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(
                f"Cannot read building footprints for {batch['uid'].iloc[0]}."
            ) from error
        if ("uid" not in footprints or footprints.crs is None or
            not footprints.index.is_unique or
            set(footprints.index) != set(batch["fid"])):
            raise ValueError(
                f"Missing building footprints or CRS for {batch['uid'].iloc[0]}."
            )
        for row in batch.itertuples(index = False):
            if footprints.at[row.fid, "uid"] != row.uid:
                raise ValueError(f"Building geometry FID/UID mismatch for {row.uid}.")
        footprints = footprints.to_crs(crs)
        for row in batch.itertuples(index = False):
            if is_slender_footprint(
                footprints.geometry.loc[row.fid], min_length, min_ratio, row.uid
            ):
                slender.add(row.uid)
    return slender


# ----------------------------------------------------------------------- #
# record the load scale for the inference results
def restore_load_scale(res, image_properties, load_scale):

    for uid, result in res.items():
        fov_shape = image_properties[uid]["fov_shape"]
        result["fov_scale"] = float(
            np.prod(fov_shape.split("x"), dtype = float) * load_scale
        )


# ----------------------------------------------------------------------- #
# load candidate footprints and annual expert volume references once
def load_geometry_correction(fp_bld, fp_ref, image_properties):
    """Keep footprint/FOV fractions and ten statistics per expert group."""

    columns = ["uid", "fid", "area", "bbox_height", "bbox_width"]
    try:
        df = pd.read_csv(fp_bld, usecols = columns, dtype = {"uid": str})
    except ValueError as error:
        raise ValueError(
            "Building parameters must include uid, fid, area, "
            "bbox_height and bbox_width."
        ) from error
    if (df["uid"].isna().any() or (df["uid"] == "").any() or
        df["uid"].duplicated().any()):
        raise ValueError("Building UIDs must be non-empty and unique.")
    df = df.set_index("uid")
    areas = pd.to_numeric(df["area"], errors = "coerce")
    invalid = ~np.isfinite(areas) | (areas <= 0)
    if invalid.any():
        raise ValueError(f"Invalid building area for {areas[invalid].index[0]}.")
    for column in ["fid", "bbox_height", "bbox_width"]:
        df[column] = pd.to_numeric(df[column], errors = "coerce")
        invalid = ~np.isfinite(df[column])
        if column == "fid":
            invalid |= (df[column] < 0) | (df[column] != np.floor(df[column]))
        else:
            invalid |= df[column] <= 0
        if invalid.any():
            raise ValueError(f"Invalid building {column} for {df.index[invalid][0]}.")
    if df["fid"].duplicated().any():
        raise ValueError("Building FIDs must be unique.")
    with open(os.path.join(fp_ref, "reference.json"), "r") as f:
        reference = json.load(f)
    expert_uids = {uid for item in reference.values() for uid in item["uid"]}

    # Screen in ground meters; retain the experts' projected FOV normalization.
    geometry, expert_fraction = {}, {"PT2": 450 / 3600}
    slender_candidates, slender_fractions = [], {}
    for uid, area, fid, bbox_height, bbox_width in zip(
        areas.index, areas.values, df["fid"].values,
        df["bbox_height"].values, df["bbox_width"].values
    ):
        try:
            meta = image_properties[uid]
            shape = np.asarray(meta["fov_shape"].split("x"), dtype = float)
            latitude = float(meta["lat"])
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"Invalid imagery geometry for {uid}.") from error
        if (shape.shape != (2,) or not np.isfinite(shape).all() or
            (shape <= 0).any() or shape[0] != shape[1] or
            not np.isfinite(latitude) or abs(latitude) >= 90):
            raise ValueError(f"Invalid imagery geometry for {uid}.")
        fov_area = float(np.prod(shape))
        if not np.isfinite(fov_area) or fov_area <= 0:
            raise ValueError(f"Invalid imagery geometry for {uid}.")
        fraction = area / fov_area
        if not np.isfinite(fraction) or fraction <= 0:
            raise ValueError(f"Invalid footprint fraction for {uid}.")
        if uid in expert_uids:
            expert_fraction[uid] = fraction
        ground_scale = np.cos(np.deg2rad(latitude))
        ground_side = shape[0] * ground_scale
        if area / ground_side ** 2 < GEOMETRY_CORRECTION_SETTINGS["max_fraction"]:
            if ground_side >= GEOMETRY_CORRECTION_SETTINGS["min_side"]:
                geometry[uid] = fraction
            # Keep a 10% projection margin (90 m at the default threshold).
            # The final length and aspect decision uses local UTM.
            elif (np.hypot(bbox_height, bbox_width) * ground_scale >=
                  0.9 * GEOMETRY_CORRECTION_SETTINGS["slender_min_length"]):
                slender_candidates.append((fid, uid))
                slender_fractions[uid] = fraction

    if slender_candidates:
        slender = load_slender_buildings(
            fp_bld, pd.DataFrame(slender_candidates, columns = ["fid", "uid"]),
            GEOMETRY_CORRECTION_SETTINGS["slender_min_length"],
            GEOMETRY_CORRECTION_SETTINGS["slender_min_ratio"]
        )
        geometry.update({uid: slender_fractions[uid] for uid in slender})

    # expert curves already include height and load_scale normalization
    correction = {}
    for item in reference.values():
        group, uids = item["ind"], item["uid"]
        if group in correction or len(uids) != 10:
            raise ValueError(f"Invalid expert group: {group}.")
        try:
            fractions = np.array([expert_fraction[uid] for uid in uids])
        except KeyError as error:
            raise ValueError(f"Missing expert geometry: {error.args[0]}.") from error
        fp = os.path.join(fp_ref, f"expert_{group}.npz")
        try:
            with np.load(fp, allow_pickle = True) as data:
                vector = data["typical"].item()
                curves = [np.asarray(vector[k], dtype = float) for k in ["grid", "fuel"]]
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"Invalid expert curves: {fp}.") from error
        if any(v.shape != (10, 8760) or not np.isfinite(v).all() or
               (v < 0).any() for v in curves):
            raise ValueError(f"Invalid expert curves: {fp}.")
        annual = sum(v.sum(axis = 1, dtype = float) for v in curves)
        volume = annual / fractions
        if not np.isfinite(volume).all():
            raise ValueError(f"Invalid expert volume references: {fp}.")
        correction[group] = {"annual": annual, "volume": volume}
    return geometry, correction


# ----------------------------------------------------------------------- #
# cap candidate weights using the experts' actual building volumes
def correct_geometry_weights(res, geometry, correction):
    """Apply one amplitude to every hour, energy and mode; do not renormalize."""

    for uid, result in res.items():
        if uid not in geometry:
            continue
        group = result["expert_group"]
        if group not in correction:
            raise ValueError(f"Missing expert correction for {uid}: {group}.")
        cluster = correction[group]
        fraction = geometry[uid]
        wt = np.asarray(result["wt"], dtype = float)
        if wt.shape != (10,) or not np.isfinite(wt).all() or (wt < 0).any():
            raise ValueError(f"Invalid building weights for {uid}.")
        total = float(wt @ cluster["annual"])
        if total == 0:
            continue
        factor = fraction * float(wt @ cluster["volume"]) / total
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(f"Invalid geometry correction for {uid}.")
        result["wt"] = (wt * min(1.0, factor)).astype(np.float32)
