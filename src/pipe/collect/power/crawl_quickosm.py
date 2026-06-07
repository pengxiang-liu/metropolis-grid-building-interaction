# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script crawls the Open-Street-Map database using the QuickOSM plugin
for the power-related features in the city.
"""

import os
import configparser
import argparse
import time

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# crawl the data using QuickOSM plugin
def crawl_quickosm(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dmp = os.path.join(fp_dir, "collection", "power", "quickosm")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]
    area = df_row["geocode_area"]
    
    # download the data
    tasks = ["line", "cable"]
    for task in tqdm(tasks):
        fp_out = os.path.join(fp_dmp, f"{task}.gpkg")
        if not os.path.exists(fp_out):
            download_by_area(processing, pqt, area, task, fp_out)
            time.sleep(2)
        else:
            print(f"Power {task} data have already been collected.")


# ----------------------------------------------------------------------- #
# download by area
def download_by_area(processing, pqt, area, task, fp_out):

    # print the info
    print(f"Downloading {fp_out}...")
    # run the crawl with retry mechanism
    total_attempts = 0
    while True:
        try:
            processing.run("quickosm:downloadosmdatainareaquery", {
                'KEY': "power",
                'VALUE': task,
                'TYPE_MULTI_REQUEST': '',
                'AREA': area,
                'TIMEOUT': 25,
                'SERVER': 'https://overpass-api.de/api/interpreter',
                'FILE': fp_out
            })
            break
        except Exception as e:
            time.sleep(2)
            total_attempts += 1
            if total_attempts >= 15:
                raise ValueError("Max attempts reached.")
    # create empty file if not exists
    if not os.path.exists(fp_out):
        pqt.layer_to_geopackage(pqt.create_empty_layer(), fp_out)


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

    # load processing framework and add the quickosm provider
    import processing
    from QuickOSM.quick_osm_processing.provider import Provider
    provider = Provider()
    QgsApplication.processingRegistry().addProvider(provider)
    from processing.core.Processing import Processing
    Processing.initialize()

    # import pyqgistool module
    import pyqgistool as pqt
    # import pandas after QGIS initialization
    import pandas as pd

    # main function
    crawl_quickosm(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()