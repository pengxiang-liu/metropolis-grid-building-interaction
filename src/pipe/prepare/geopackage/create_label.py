# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script processes the label data and outputs as a geopackage file.
"""

import os
import configparser
import argparse

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def create_label(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "label", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_dmp, "complex.gpkg")
    fp_out = os.path.join(fp_dmp, "label.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Geopackage data for label have already been prepared.")
        return
    
    # initialize the label dictionary
    label = {"height": [], "construction_year": [], "use_type": []}

    # filter the features with the specified attributes
    layer_pkg = QgsVectorLayer(fp_pkg + "|layername=building_crs4326", 
                               "temporary", "ogr")
    n_feature = layer_pkg.featureCount()
    for f in tqdm(layer_pkg.getFeatures(), total = n_feature):
        for k in label.keys():
            if f[k] != "":
                label[k].append(f)
    # convert the features into layers and store as geopackage files
    layers = []
    for k, v in label.items():
        fp_exp = os.path.join(fp_tmp, f"{k}.gpkg")
        pqt.layer_to_geopackage(pqt.create_layer_from_features(v), fp_exp)
        layers.append(fp_exp)
    
    # package the layers into a single geopackage file
    print("Packaging the data into a single geopackage file ...")
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:package"
    para = {"LAYERS": layers, "OUTPUT": fp_out, "OVERWRITE": True,
            "SAVE_STYLES": False, "SAVE_METADATA": False}
    processing.run(tool, para, feedback = feedback)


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
        create_label(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
