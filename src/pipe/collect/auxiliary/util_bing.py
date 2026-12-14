# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script stores the utility functions for downloading the Microsoft 
building footprints dataset.
"""

import os
import mercantile
import shapely
import pandas as pd
import geopandas as gpd

from util_download import tqdm_downloader


# ----------------------------------------------------------------------- #
# download the Microsoft building footprints dataset
def download_bing_map_tile(location, feats_pkg, fp_map, fp_msb):
    
    # download the building footprints for each tile
    domain = "https://bfppub.blob.core.windows.net"
    update = "%24web/2026-08-13"
    target = "dataset-links.csv"
    if not os.path.exists(fp_msb):
        df_msb = pd.read_csv(f"{domain}/{update}/{target}", dtype = str)
        df_msb.to_csv(fp_msb, index = False)
    else:
        df_msb = pd.read_csv(fp_msb, dtype = str)

    # iterate zones
    quad_keys = []
    for extent in feats_pkg.values():
        # get the coordinates
        x_min, x_max = extent.xMinimum(), extent.xMaximum()
        y_min, y_max = extent.yMinimum(), extent.yMaximum()
        # determine which tiles intersect the area of interest
        temp_keys = set()
        tiles = mercantile.tiles(x_min, y_min, x_max, y_max, zooms = 9)
        for tile in list(tiles):
            temp_keys.add(mercantile.quadkey(tile))
        temp_keys = list(temp_keys)
        for k in temp_keys:
            if k not in quad_keys:
                quad_keys.append(k)

    # iterate the quad keys and download the files
    for n, quad_key in enumerate(quad_keys):
        print(f"[{n + 1}/{len(quad_keys)}] Downloading {quad_key} ...")
        # get the row in the database-links.csv file
        rows = df_msb[
            (df_msb["QuadKey"] == quad_key) & 
            (df_msb["Location"] == location)
        ]
        if rows.shape[0] == 1:
            # download the raw csv.gz file
            fp_url = os.path.join(fp_map, f"{quad_key}.csv.gz")
            if not os.path.exists(fp_url):
                url = rows.iloc[0]["Url"]
                tqdm_downloader(url, fp_url)
            # read the raw csv.gz file and convert to GeoPackage
            fp_key = os.path.join(fp_map, f"{quad_key}.gpkg")
            if not os.path.exists(fp_key):
                # read the file
                df = pd.read_json(fp_url, lines = True)
                df["geometry"] = df["geometry"].apply(shapely.geometry.shape)
                gdf = gpd.GeoDataFrame(df, crs = 4326)
                gdf.to_file(fp_key, driver = "GPKG")
        elif rows.shape[0] > 1:
            raise ValueError(f"Multiple returns for: {quad_key}")
        else:
            raise ValueError(f"No return for: {quad_key}")

    # return the list of downloaded files
    return [os.path.join(fp_map, f"{k}.gpkg") for k in quad_keys]