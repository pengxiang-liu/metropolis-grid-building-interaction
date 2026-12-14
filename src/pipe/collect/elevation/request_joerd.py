# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the gridded elevation tiles data (Terrain-Tiles) 
from https://registry.opendata.aws/terrain-tiles
"""

import os
import configparser
import argparse
import math
import numpy as np

from qgis.core import *
from tqdm.contrib.itertools import product
from urllib3 import PoolManager


# ----------------------------------------------------------------------- #
# main function
def request_joerd(config, args, processing, pqt):

    # get info
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "joerd", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_dmp = os.path.join(fp_col, "elevation")
    fp_out = os.path.join(fp_dmp, "terrain.tif")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Elevation data have already been collected.")
        return

    # load the boundary layer
    vlayer = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    # get coordinates range
    x_min, x_max, y_min, y_max = 180, -180, 90, -90
    for f in [i for i in vlayer.getFeatures()]:
        bbox = f.geometry().boundingBox()
        if bbox.xMinimum() < x_min:
            x_min = bbox.xMinimum()
        if bbox.xMaximum() > x_max:
            x_max = bbox.xMaximum()
        if bbox.yMinimum() < y_min:
            y_min = bbox.yMinimum()
        if bbox.yMaximum() > y_max:
            y_max = bbox.yMaximum()
    
    # get tile coordinates
    z = 12
    x_min_tile, y_min_tile = lat_lon_to_tile(y_min, x_min, z)
    x_max_tile, y_max_tile = lat_lon_to_tile(y_max, x_max, z)
    lon_range = np.arange(x_min_tile, x_max_tile + 1, 1)
    lat_range = np.arange(y_max_tile, y_min_tile + 1, 1)
    assert len(lon_range) > 0 and len(lat_range) > 0, "No tiles found!"

    # download the tiles
    input_layers = []
    for lon, lat in product(lon_range, lat_range):
        url = "https://s3.amazonaws.com/elevation-tiles-prod/geotiff/"
        url = url + "{}/{}/{}.tif".format(z, lon, lat)
        http = PoolManager()
        fp = os.path.join(fp_tmp, f"lon{lon}_lat{lat}.tif")
        if not os.path.exists(fp):
            with open(fp, 'wb') as f:
                response = http.request('GET', url)
                f.write(response.data)
        input_layers.append(fp)
    
    # merge raster layers
    fp_mer = os.path.join(fp_tmp, "all_merged.tif")
    if not os.path.exists(fp_mer):
        tool = "gdal:merge"
        para = {"INPUT": input_layers, "DATA_TYPE": 5, "OUTPUT": fp_mer}
        processing.run(tool, para)

    # clip
    extent = f"{x_min:.9f},{x_max:.9f},{y_min:.9f},{y_max:.9f} [EPSG:4326]"
    fp_clp = os.path.join(fp_tmp, "all_clipped.tif")
    if not os.path.exists(fp_clp):
        tool = "gdal:cliprasterbyextent"
        para = {"INPUT": fp_mer, "PROJWIN": extent, "OUTPUT": fp_clp}
        processing.run(tool, para)

    # reproject
    if not os.path.exists(fp_out):
        tool = "gdal:warpreproject"
        para = {
            'INPUT': fp_clp,
            'SOURCE_CRS': QgsCoordinateReferenceSystem('EPSG:3857'),
            'TARGET_CRS': QgsCoordinateReferenceSystem('EPSG:4326'),
            'OUTPUT': fp_out
        }
        processing.run(tool, para)
    
    # clean xml files
    for f in os.listdir(fp_tmp):
        if f.endswith(".xml"):
            os.remove(os.path.join(fp_tmp, f))


# ----------------------------------------------------------------------- #
# convert latitude and longitude to tile coordinates
def lat_lon_to_tile(lat, lon, z = 12):
    # convert latitude and longitude to radians
    lat_rad = math.radians(lat)
    # calculate tile coordinates
    n = 2 ** z
    x_tile = int((lon + 180) / 360 * n)
    y_tile = int((1 - math.asinh(math.tan(lat_rad)) / math.pi) / 2 * n)
    # return tile coordinates
    return (x_tile, y_tile)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")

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
    from pyqgistool import shutdown_qgis
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    try:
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
        request_joerd(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
