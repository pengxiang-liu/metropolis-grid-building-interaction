# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the OpenStreetMap data from Geofabrik database, and
extracts the data for each city based on the boundary.
"""

import os
import configparser
import argparse
import tempfile
import hashlib

from qgis.core import *
from tqdm import tqdm
from zipfile import ZipFile
from urllib.request import urlopen, urlretrieve


# ----------------------------------------------------------------------- #
# retrieve the data from Geofabrik archive
def retrieve_geofabrik(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")

    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]

    # get the geofabrik info
    link = df_row["geofabrik_links"]
    url = "https://download.geofabrik.de/" + link + "-latest-free.shp"
    link_split = link.split("/")
    continent, country_or_region = link_split[0], link_split[1]
    zipfile_name = "-".join(link_split[1:])
    # set the path
    fp_cor = os.path.join(config.get("path", ".tmp"), "download", 
                          "geofabrik", continent, country_or_region)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", 
                          next(tempfile._get_candidate_names()))
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_zip = os.path.join(fp_cor, zipfile_name + ".zip")
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_dmp = os.path.join(fp_col, "osm", "geofabrik")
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

    # check
    check = [os.path.exists(os.path.join(fp_dmp, f"{v}.gpkg")) 
             for v in pipeline.values()]
    if all(check):
        print("Geofabrik data have already been collected.")
        return
    
    # get the raw data
    get_geofabrik_data(url, fp_zip, update_to_latest = False)
    # extraction pipeline
    for k, v in pipeline.items():
        extract_features(processing, fp_tmp, fp_zip, fp_bnd, fp_dmp, k, v)


# ----------------------------------------------------------------------- #
# get the raw data
def get_geofabrik_data(url, fp_zip, update_to_latest = False):
    
    # urls for .md5 and .zip files
    url_md5, url_zip = url + ".zip.md5", url + ".zip"
    # download .md5 file
    md5_check = urlopen(url_md5).read().decode('utf-8').split()[0]
    # download .zip file
    if os.path.exists(fp_zip):
        with open(fp_zip, "rb") as f:
            md5_local = hashlib.md5(f.read()).hexdigest()
        if md5_local == md5_check:
            print("File is up-to-date.")
        else:
            if update_to_latest:
                print("File is outdated, start updating...")
                os.remove(fp_zip)
                download(url_zip, fp_zip)
            else:
                print("File is outdated, but update is disabled.")
    else:
        print("File does not exist, start downloading...")
        download(url_zip, fp_zip)


# ----------------------------------------------------------------------- #
# download url with progress bar
def download(url, fp_out):
    class tqdm_wget(tqdm):
        def update_to(self, b = 1, bsize = 1, tsize = None):
            if tsize is not None:
                self.total = tsize
            return self.update(b * bsize - self.n)
    print("Downloading", url)
    with tqdm_wget(unit = "B", unit_scale = True, unit_divisor = 1024,
                   miniters = 1) as tw:
        urlretrieve(url, fp_out, reporthook = tw.update_to, data = None)


# ----------------------------------------------------------------------- #
# extract features from the raw data
def extract_features(processing, fp_tmp, fp_zip, fp_bnd, fp_dmp, k, v):

    # set the path
    fp_out = os.path.join(fp_dmp, f"{v}.gpkg")
    if os.path.exists(fp_out):
        print(f"{v} already exists, skip extraction.")
        return
    # extract the .zip file
    with ZipFile(fp_zip, "r") as z:
        for f in z.namelist():
            if f.startswith(f"gis_osm_{k}_free_1"):
                z.extract(f, fp_tmp)
    # create the spatial index
    processing.run("native:createspatialindex", {
        "INPUT": os.path.join(fp_tmp, f"gis_osm_{k}_free_1.shp"),
    })
    # extract by location
    processing.run("native:extractbylocation", {
        "INPUT": os.path.join(fp_tmp, f"gis_osm_{k}_free_1.shp"),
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
    retrieve_geofabrik(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()