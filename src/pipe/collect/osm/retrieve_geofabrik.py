# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the OpenStreetMap data (both in .gpkg and .pbf 
formats) from Geofabrik database.
"""

import os
import configparser
import argparse
import hashlib

from qgis.core import *
from tqdm import tqdm
from urllib.error import HTTPError
from urllib.request import urlopen, urlretrieve


# ----------------------------------------------------------------------- #
# retrieve the data from Geofabrik archive
def retrieve_geofabrik(config, args, processing, pqt):

    # get the argument
    city = args.city
    # get the Geofabrik download link for the city
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]
    link = df_row["geofabrik_links"]
    url_base = "https://download.geofabrik.de/" + link
    url_pkg = url_base + "-latest-free.gpkg.zip"
    url_pbf = url_base + "-latest.osm.pbf"
    link_split = link.split("/")
    continent, country_or_region = link_split[0], link_split[1]
    file_name = link_split[-1]
    # set the path
    fp_dmp = os.path.join(
        config.get("path", ".tmp"), "download",
        "geofabrik", continent, country_or_region
    )
    fp_zip = os.path.join(fp_dmp, f"{file_name}-latest-free.gpkg.zip")
    fp_pbf = os.path.join(fp_dmp, f"{file_name}-latest.osm.pbf")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # check the processed outputs
    if all([os.path.exists(i) for i in [fp_pbf, fp_zip]]):
        print("Geofabrik data have already been collected.")
        return

    # get the raw data
    if not os.path.exists(fp_pbf):
        get_geofabrik_data(url_pbf, fp_pbf, update_to_latest = False)
    if not os.path.exists(fp_zip):
        get_geofabrik_data(url_pkg, fp_zip, update_to_latest = False)


# ----------------------------------------------------------------------- #
# get a raw data file
def get_geofabrik_data(url, fp_out, update_to_latest = False):
    
    # GeoPackage archives do not always have an accompanying checksum file.
    try:
        md5_check = urlopen(url + ".md5").read().decode("utf-8").split()[0]
    except HTTPError as e:
        if e.code != 404:
            raise
        md5_check = None

    if os.path.exists(fp_out):
        if md5_check is None:
            print("File already exists; no remote checksum is available.")
            return
        md5_hash = hashlib.md5()
        with open(fp_out, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                md5_hash.update(chunk)
        md5_local = md5_hash.hexdigest()
        if md5_local == md5_check:
            print("File is up-to-date.")
        else:
            if update_to_latest:
                print("File is outdated, start updating...")
                os.remove(fp_out)
                download(url, fp_out)
            else:
                print("File is outdated, but update is disabled.")
    else:
        print("File does not exist, start downloading...")
        download(url, fp_out)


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
        retrieve_geofabrik(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
