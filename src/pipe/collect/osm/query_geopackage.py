# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script queries the GPKG data from Geofabrik archive for each city 
based on the boundary.
"""

import os
import configparser
import argparse

from qgis.core import *
from tqdm import tqdm
from zipfile import ZipFile


# ----------------------------------------------------------------------- #
# query the GeoPackage from the Geofabrik archive
def query_geopackage(config, args, processing, pqt):

    # get the argument
    city = args.city
    # get the Geofabrik download link for the city
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]
    link = df_row["geofabrik_links"]
    link_split = link.split("/")
    continent, country_or_region = link_split[0], link_split[1]
    file_name = link_split[-1]
    # set the path
    fp_cor = os.path.join(
        config.get("path", ".tmp"), "download",
        "geofabrik", continent, country_or_region
    )
    fp_box = os.path.join(config.get("path", ".tmp"), "sandbox")
    fp_tmp = os.path.join(fp_box, "collection", "geofabrik")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_zip = os.path.join(fp_cor, f"{file_name}-latest-free.gpkg.zip")
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_dmp = os.path.join(fp_col, "osm", "geopackage")
    for f in [fp_cor, fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # define the extraction pipeline
    pipeline = {
        "buildings_a": "building",  # building
        "landuse_a": "land_use",  # land use
        "pois_a": "area_of_interest",  # area of interest
        "pofw_a": "place_of_worship",  # place of worship
        "pois": "point_of_interest",  # point of interest
        "traffic_a": "traffic",  # traffic
        "transport_a": "transport",  # transport
        "roads": "road",  # road
    }

    # check the processed outputs
    check = [os.path.exists(os.path.join(fp_dmp, f"{v}.gpkg")) 
             for v in pipeline.values()]
    if all(check):
        print("Geofabrik data have already been collected.")
        return

    # unzip the archive
    fp_pkg = extract_geopackage(fp_zip, fp_tmp)
    # run the extraction pipeline for each feature
    for k, v in tqdm(pipeline.items()):
        extract_features(processing, fp_pkg, fp_bnd, fp_dmp, k, v)


# ----------------------------------------------------------------------- #
# extract the GeoPackage archive
def extract_geopackage(fp_zip, fp_tmp):

    with ZipFile(fp_zip, "r") as z:
        gpkg_files = [f for f in z.namelist() if f.endswith(".gpkg")]
        if len(gpkg_files) != 1:
            raise ValueError(
                f"Expected one GeoPackage, found {len(gpkg_files)}.")
        gpkg_file = gpkg_files[0]
        z.extract(gpkg_file, fp_tmp)
    return os.path.join(fp_tmp, *gpkg_file.split("/"))


# ----------------------------------------------------------------------- #
# extract features from the raw data
def extract_features(processing, fp_pkg, fp_bnd, fp_dmp, k, v):

    # set the path
    fp_out = os.path.join(fp_dmp, f"{v}.gpkg")
    if os.path.exists(fp_out):
        print(f"{v} already exists, skip extraction.")
        return
    fp_lyr = f"{fp_pkg}|layername=gis_osm_{k}_free"
    # extract by location
    processing.run("native:extractbylocation", {
        "INPUT": fp_lyr,
        "PREDICATE": [6],
        "INTERSECT": fp_bnd,
        "OUTPUT": fp_out
    })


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
        query_geopackage(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
