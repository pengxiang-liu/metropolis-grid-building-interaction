# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script extracts the fishnet parameters.
"""

import os
import configparser
import argparse
import numpy as np

from qgis.core import *
from scipy.spatial import cKDTree


# ----------------------------------------------------------------------- #
# main function
def extract_fishnet(config, args, processing, pqt):

    # get the argument
    city = args.city
    hv = f"{args.spacing}x{args.spacing}"
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_pkg = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs3857.gpkg")
    fp_dmp = os.path.join(fp_dir, "preparation", "parameter")
    fp_out = os.path.join(fp_dmp, "fishnet.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Parameters for fishnet have already been extracted.")
        return

    # find neighbors within radius
    vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    features = list(vlayer.getFeatures())
    points = []
    for f in features:
        centroid = f.geometry().centroid().asPoint()
        points.append([centroid.x(), centroid.y()])
    tree = cKDTree(np.array(points))
    neighbors = tree.query_ball_tree(
        tree, r = args.spacing * np.sqrt(2) + 1
    )
    data = []
    for i, f in enumerate(features):
        neighbor_idx = neighbors[i]
        neighbor_idx.remove(i)
        neighbor_ids = "|".join([features[x]["zone_id"]
                                 for x in neighbor_idx])
        data.append({"zone_id": f["zone_id"], "neighbor_ids": neighbor_ids})
    
    # convert the data into a dataframe and store as csv file
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    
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
        extract_fishnet(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
