# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script extracts the generator parameters.
"""

import os
import configparser
import argparse

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def extract_generator(config, args, processing, pqt):

    # get the argument
    city = args.city
    threshold = args.threshold
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_src, "power.gpkg|layername=generator")
    fp_dmp = os.path.join(fp_dir, "preparation", "parameter")
    fp_out = os.path.join(fp_dmp, "generator.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # if os.path.exists(fp_out):
    #     print("Parameters for generator have already been extracted.")
    #     return
    
    # load the generator layer
    data = []
    vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    fields = vlayer.fields().names()[1:]  # exclude the id field
    for f in tqdm(vlayer.getFeatures(), total = vlayer.featureCount()):
        attr = f.attributes()
        if f["inside"] == "True" and float(f["capacity (MW)"]) >= threshold:
            data.append(attr[1:])
    # convert the data into a dataframe and store as csv file
    df = pd.DataFrame(data, columns = fields)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--threshold", type = float, default = 100,
                        help = "minimum capacity threshold (MW)")
    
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
    extract_generator(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()