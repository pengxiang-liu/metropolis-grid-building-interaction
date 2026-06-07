# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export the proportion of grid and fossil-fuel
based flexibility (shiftable load) in the total energy end-use.
"""

import os
import sys
import configparser
import argparse
import numpy as np

from tqdm import tqdm
from qgis.core import *


# ----------------------------------------------------------------------- #
# export flexibility in end use
def export_flexibility_in_energy_end_use(config, args, processing, pqt):
    
    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_map = os.path.join(fp_dec, "geodata", "heatmap.gpkg")
    fp_dmp = os.path.join(fp_dec, "tabular")
    fp_out = os.path.join(fp_dmp, "flexibility_in_energy_end_use.csv")
    # create the directory if not exists
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # load the data
    vlayer = QgsVectorLayer(fp_map, "temporary", "ogr")

    # extract the information
    data = []
    for f in tqdm(vlayer.getFeatures(), total = vlayer.featureCount()):
        grid_flex, grid_load = f["grid_flex"], f["grid_load"]
        fuel_flex, fuel_load = f["fuel_flex"], f["fuel_load"]
        total_load = grid_load + fuel_load
        if total_load >= 1e-6:
            grid_ratio = grid_flex / total_load
            fuel_ratio = fuel_flex / total_load
            data.append({
                "heatmap_id": f.id(),
                "grid_flex_ratio": np.round(grid_ratio, 4),
                "fuel_flex_ratio": np.round(fuel_ratio, 4),
                "total_load": np.round(total_load, 4)
            })
    assert len(data) != 0, "No valid data found!"

    # save the data
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = True)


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
    export_flexibility_in_energy_end_use(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()