# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the global building database from Microsoft Bing Maps 
for each city.
"""

import os
import configparser
import argparse
import mercantile
import geopandas as gpd

from qgis.core import *
from tqdm import tqdm
from urllib import request
from shapely import geometry


# ----------------------------------------------------------------------- #
# retrieve the building database from Microsoft Bing Maps
def download_region_data(config, args, processing, pqt):

    # get the argument
    city = args.city
    spacing = args.spacing  # spacing of the fishnet
    hv = f"{spacing}x{spacing}"
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs4326.gpkg")
    fp_dmp = os.path.join(fp_dir, "collection", "bing")
    fp_reg = os.path.join(fp_dmp, "region")
    for f in [fp_reg]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # download the building footprints for each tile
    url = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
    df_msb = pd.read_csv(url, dtype = str)
    
    # load the .csv files
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]

    # check the location
    if df_row["country/region"] in ["China", "Hong Kong"]:
        print(f"{city} is in China, skip MS-Buildings data collection.")
        return

    # load the layer and get the features
    layer_pkg = QgsVectorLayer(fp_net, "temporary", "ogr")
    feats_pkg = {f.attributeMap()["zone_id"]: f.geometry().boundingBox()
                 for f in layer_pkg.getFeatures()}
    # iterate zones
    quad_keys = []
    for extent in feats_pkg.values():
        # location
        location = df_row["country/region"].replace(" ", "")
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

    # check if the data for the tiles have already been collected
    error = []
    for quad_key in quad_keys:
        fp = os.path.join(fp_reg, f"{quad_key}.gpkg")
        if not os.path.exists(fp):
            error.append(quad_key)
    if len(error) == 0:
        print(f"Bing region data have already been collected.")
        return
    # download the building footprints for each tile
    for quad_key in tqdm(quad_keys):
        process_quad_key(df_msb, location, quad_key, fp_reg)


# ----------------------------------------------------------------------- #
# process each quad key
def process_quad_key(df_msb, location, quad_key, fp_reg):
    # get the row in the database-links.csv file
    rows = df_msb[
        (df_msb["QuadKey"] == quad_key) & 
        (df_msb["Location"] == location)
    ]
    if rows.shape[0] == 1:
        # download the raw csv.gz file
        fp_url = os.path.join(fp_reg, f"{quad_key}.csv.gz")
        if not os.path.exists(fp_url):
            url = rows.iloc[0]["Url"]
            request.urlretrieve(url, fp_url)
        # read the raw csv.gz file and convert to GeoPackage
        fp_key = os.path.join(fp_reg, f"{quad_key}.gpkg")
        if not os.path.exists(fp_key):
            # read the file
            df = pd.read_json(fp_url, lines = True)
            df["geometry"] = df["geometry"].apply(geometry.shape)
            gdf = gpd.GeoDataFrame(df, crs = 4326)
            gdf.to_file(fp_key, driver = "GPKG")
    elif rows.shape[0] > 1:
        raise ValueError(f"Multiple returns for: {quad_key}")
    else:
        raise ValueError(f"No return for: {quad_key}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Singapore",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--num_workers", type = int, default = 4,
                        help = "number of workers for parallel processing")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    # load providers
    qgis_app.initQgis()

    # load processing framework
    import processing
    from processing.core.Processing import Processing
    Processing.initialize()

    # import pyqgistool module
    import pyqgistool as pqt
    # import pandas after QGIS initialization
    import pandas as pd

    # main function
    download_region_data(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()