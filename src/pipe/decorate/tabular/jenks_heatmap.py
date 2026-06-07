# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2025, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to calculate the jenks natural breaks for the 
heatmap of the city.
"""

import os
import sys
import configparser
import argparse

from tqdm import tqdm
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# jenks natural breaks heatmap
def jenks_heatmap(config, args, processing, pqt):

    # get the arguments
    city = args.city
    n_breaks = args.n_breaks
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_pkg = os.path.join(fp_dec, "geodata", "heatmap.gpkg")
    fp_dmp = os.path.join(fp_dec, "tabular")
    fp_out = os.path.join(fp_dmp, "jenks_heatmap.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # load the layer
    layer_pkg = QgsVectorLayer(fp_pkg, "temporary", "ogr")

    # classify the flexibility using jenks natural breaks
    qcj = QgsClassificationJenks()
    jnb = qcj.classesV2(layer_pkg, "grid_flex", n_breaks)[0]
    bnd = [[i.lowerBound(), i.upperBound()] for i in jnb]

    # save the result
    df = pd.DataFrame(bnd, columns = ["lower_bound", "upper_bound"])
    df = df.round(4)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--n_breaks", type = int, default = 20,
                        help = "number of breaks for jenks natural breaks")
    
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
    jenks_heatmap(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()