# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for New York, US:
- NYC Data Portal
- Map PLUTO
"""

import os
import configparser
import argparse
import subprocess
import shutil
import json
import numpy as np

from qgis.core import *
from tqdm import tqdm
from zipfile import ZipFile
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download the building footprint data from the NYC Data Portal
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "NYC Building")
    fp_key = os.path.join(config.get("path", "res"), "private", 
                          "portal.json")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_raw = os.path.join(fp_dld, "building_footprints.geojson")
    fp_out = os.path.join(fp_dmp, "building_footprints.gpkg")
    # create the necessary folders
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if all([os.path.exists(f) for f in [fp_raw, fp_out]]):
        print("Building footprints data collection completed.")
        return

    # get the api key
    with open(fp_key, "r") as f:
        data = json.load(f)
        app_token = data["socrata"]["app_token"]

    # set the request url and parameters
    domain = "data.cityofnewyork.us"
    target = "5zhs-2jue"
    params = {"accessType": "DOWNLOAD", "app_token": app_token}
    url = f"https://{domain}/api/v3/views/{target}/query.geojson"
    url = url + "?" + "&".join([f"{k}={v}" for k, v in params.items()])
    # request the data
    if not os.path.exists(fp_raw):
        tqdm_downloader(url, fp_raw)

    # format conversion: GeoJSON to GPKG
    cmd = ["ogr2ogr", "-progress", "-f", "GPKG", "-t_srs", "EPSG:4326", 
           fp_out, fp_raw]
    if not os.path.exists(fp_out):
        subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# download the map PLUTO data
def download_building_attributes(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Map PLUTO")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_zip = os.path.join(fp_dld, "nyc_mappluto_26v2_shp.zip")
    fp_ext = os.path.join(fp_dld, "nyc_mappluto_26v2_shp")
    fp_out = os.path.join(fp_dmp, "building_attributes.gpkg")
    # create the necessary folders
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # download the Map PLUTO data
    domain = "https://s-media.nyc.gov"
    agency = "agencies/dcp/assets/files/zip/data-tools/bytes/mappluto"
    target = "nyc_mappluto_26v2_shp.zip"
    url = f"{domain}/{agency}/{target}"
    if not os.path.exists(fp_zip):
        tqdm_downloader(url, fp_zip)

    # unzip the Map PLUTO data
    if not os.path.exists(fp_ext):
        with ZipFile(fp_zip, "r") as zip_ref:
            zip_ref.extractall(fp_ext)

    # convert the shapefile to geopackage
    if not os.path.exists(fp_out):
        cmd = ["ogr2ogr", "-progress", "-f", "GPKG", "-t_srs", "EPSG:4326", 
               fp_out, fp_ext]
        subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# match the coordinates of footprints and attributes geographically
def match_coordinates(config, args, processing, pqt):

    # get the argument
    city = args.city
    threshold = args.threshold
    # set the path
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_pkg = os.path.join(fp_wsp, "inputs", "building_footprints.gpkg")
    fp_atr = os.path.join(fp_wsp, "inputs", "building_attributes.gpkg")
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_val = os.path.join(fp_dmp, "step1_validation.gpkg")
    fp_ext = os.path.join(fp_dmp, "step2_extraction.gpkg")
    fp_mat = os.path.join(fp_dmp, "step3_matching.gpkg")
    fp_out = os.path.join(fp_wsp, "building.gpkg")
    for f in [fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Building footprint-attribute matching completed.")
        return

    # define distance-area measurement
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # define land-use mapper
    land_use_mapper = {
        "01": "House",  # One & Two Family Buildings
        "02": "Apartment",  # Multi-Family Walk-Up Buildings
        "03": "Apartment",  # Multi-Family Elevator Buildings
        "04": "Residential & Commercial",  # Mixed Residential & Commercial Buildings
        "05": "Commercial & Office",  # Commercial & Office Buildings
        "06": "Industrial & Manufacturing",  # Industrial & Manufacturing Buildings
        "07": "Transportation & Utility",  # Transportation & Utility
        "08": "Public Facilities & Institutions",  # Public Facilities & Institutions
        "09": "Open Space & Outdoor Recreation",  # Open Space & Outdoor Recreation
        "10": "Parking Facilities",  # Parking Facilities
        "11": "Vacant Land"  # Vacant Land
    }

    # validation
    if not os.path.exists(fp_val):
        print("Step [1/3]: Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_pkg, "METHOD": 2, "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)

    # extract the building footprints based on city boundary
    if not os.path.exists(fp_ext):
        print("Step [2/3]: Extracting buildings from city boundary...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:extractbylocation"
        para = {"INPUT": fp_val, "PREDICATE": [6], "INTERSECT": fp_cit,
                "OUTPUT": fp_ext}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of building footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [3/3]: Matching building footprints and attributes...")
        layer_ext = QgsVectorLayer(fp_ext, "temporary", "ogr")
        layer_atr = QgsVectorLayer(fp_atr, "temporary", "ogr")
        total_ext = layer_ext.featureCount()
        total_atr = layer_atr.featureCount()
        # refactor the map PLUTO layer
        pluto = {}
        for f in tqdm(layer_atr.getFeatures(), total = total_atr):
            field = ["LandUse", "YearBuilt", "NumFloors", "NumBldgs"]
            pluto[str(int(f["bbl"]))] = {k: f[k] for k in field}
        # update the building attributes
        attrs, geoms = [], []
        for f in tqdm(layer_ext.getFeatures(), total = total_ext):
            temp = {"type": "", "year": "", "height": ""}
            i = f["mappluto_bbl"]
            # update type
            if i in pluto:
                if pluto[i]["LandUse"] in land_use_mapper:
                    temp["type"] = land_use_mapper[pluto[i]["LandUse"]]
            # update year
            if f["construction_year"] is not None:
                if 1000 <= int(f["construction_year"]) <= 2030:
                    temp["year"] = f["construction_year"]
            if temp["year"] == "" and i in pluto:
                if int(pluto[i]["NumBldgs"]) == 1:
                    if pluto[i]["YearBuilt"] is not None:
                        if 1000 <= int(pluto[i]["YearBuilt"]) <= 2030:
                            temp["year"] = pluto[i]["YearBuilt"]
            # update height (feet to meters)
            ht = f["height_roof"]
            if ht is not None:
                ht = float(ht)
                if np.isfinite(ht) and ht > 0:
                    temp["height"] = round(ht * 0.3048, 1)
            if temp["height"] == "" and i in pluto:
                if int(pluto[i]["NumBldgs"]) == 1:
                    ht = pluto[i]["NumFloors"]
                    if ht is not None:
                        ht = float(ht)
                        if np.isfinite(ht) and ht > 0:
                            temp["height"] = round(ht * 3.0, 1)
            # append the attributes and geometries
            attrs.append(temp)
            geoms.append(f.geometry())
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_mat, crs = "EPSG:4326"
        )

    # copy the final output to the target folder
    shutil.copy(fp_mat, fp_out)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "New_York",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--threshold", type = int, default = 20,
                        help = "threshold for location matching (m)")
    parser.add_argument("--num_workers", type = int, default = 4,
                        help = "number of workers for parallel processing")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# main function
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
        # import geopandas after QGIS initialization
        import geopandas as gpd

        # main function
        if args.city in ["New_York"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_attributes(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
