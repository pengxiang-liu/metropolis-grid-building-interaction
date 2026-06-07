# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the weather data from the Climate.OneBuilding.Org
repository.
"""

import os
import configparser
import argparse
import requests
import shutil

from qgis.core import *
from zipfile import ZipFile


# ----------------------------------------------------------------------- #
# main function
def request_one_building(config, args, processing, pqt):

    # get info
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "weather", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dmp = os.path.join(fp_dir, "collection", "weather")
    fp_out = os.path.join(fp_dmp, f"{city} (TMY).epw")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Weather data have already been collected.")
        return
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == args.city].iloc[0]
    url = df_row["weather"]

    # download the data
    filename = url.split("/")[-1]
    fp_zip = os.path.join(fp_tmp, filename)
    if not os.path.exists(fp_zip):
        with requests.get(url, stream = True, timeout = 120) as resp:
            resp.raise_for_status()
            with open(fp_zip, "wb") as f:
                for chunk in resp.iter_content(chunk_size = 8192):
                    f.write(chunk)
    
    # unzip the data
    with ZipFile(fp_zip, "r") as zf:
        files = zf.namelist()
        for f in files:
            if f.endswith(".epw"):
                zf.extract(f, fp_tmp)
                break
    
    # move the data
    fp_epw = os.path.join(fp_tmp, f)
    shutil.move(fp_epw, fp_out)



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
    request_one_building(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()