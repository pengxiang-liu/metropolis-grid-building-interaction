# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the intersection layer.
"""

import os
import configparser
import argparse
import numpy as np

from tqdm import tqdm
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# export fishnet and building intersection
def export_intersection(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pkg = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_pkg, "complex.gpkg|layername=building_crs4326")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_net = os.path.join(fp_dmp, "fishnet.gpkg")
    fp_out = os.path.join(fp_dmp, "intersection.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Intersection layer have already been exported.")
        return

    # intersection
    if not os.path.exists(fp_out):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_bld, "OVERLAY": fp_net, "OUTPUT": fp_out, 
                "INPUT_FIELDS": [], "OVERLAY_FIELDS": [], "GRID_SIZE": None,
                "OVERLAY_FIELDS_PREFIX": ""}
        processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# create a memory polygon layer
def create_memory_layer(crs, field_names, field_type):

    layer = QgsVectorLayer(f"Polygon?crs={crs}", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = name, type = field_type, len = 80)
        for name in field_names
    ])
    return layer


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
        export_intersection(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
