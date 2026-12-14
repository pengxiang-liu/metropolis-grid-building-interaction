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
import logging
import sys
import time

from qgis.core import *
from qgis.PyQt.QtCore import qFormatLogMessage, qInstallMessageHandler
from contextlib import contextmanager
from tqdm import tqdm


# ----------------------------------------------------------------------- #
@contextmanager
def quiet_quickosm():
    """Silence QuickOSM logs during a synchronous run"""
    logger = logging.getLogger("QuickOSM")
    was_disabled = logger.disabled

    def qt_message_handler(message_type, context, message):
        if message.startswith("content-type missing in HTTP POST,"):
            return
        if message.startswith("Logged critical:") and "QuickOSM" in message:
            return
        if previous_handler is not None:
            previous_handler(message_type, context, message)
        else:
            sys.stderr.write(
                qFormatLogMessage(message_type, context, message) + "\n"
            )

    previous_handler = qInstallMessageHandler(qt_message_handler)
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = was_disabled
        qInstallMessageHandler(previous_handler)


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
    tasks = ["line", "cable", "tower", "substation"]
    for task in tqdm(tasks):
        fp_out = os.path.join(fp_dmp, f"{task}.gpkg")
        if not os.path.exists(fp_out):
            download_by_area(processing, pqt, area, task, fp_out)
        else:
            print(f"Power {task} data have already been collected.")


# ----------------------------------------------------------------------- #
# download by area
def download_by_area(processing, pqt, area, task, fp_out):

    # run the crawl with retry mechanism
    total_attempts = 0
    while True:
        try:
            with quiet_quickosm():
                processing.run("quickosm:downloadosmdatainareaquery", {
                    'KEY': "power",
                    'VALUE': task,
                    'TYPE_MULTI_REQUEST': '',
                    'AREA': area,
                    'TIMEOUT': 25,
                    'SERVER': 'https://overpass-api.de/api/interpreter',
                    'FILE': fp_out
                }, feedback = QgsProcessingFeedback(False))
            break
        except Exception as e:
            time.sleep(10)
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
    finally:
        shutdown_qgis(qgis_app)
