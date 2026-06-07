# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the load demand and flexibility capacity for all 
buildings in the city.
"""

import os
import configparser
import argparse
import tempfile
import numpy as np

from tqdm import tqdm
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# export building
def export_building(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bld = os.path.join(fp_dir, "preparation", "geopackage", 
                          "complex.gpkg|layername=building_crs4326")
    fp_agg = os.path.join(fp_dir, "estimation", "distillation", 
                          "aggregated")
    fp_ibg = os.path.join(fp_agg, "GRID_indexed_by_building.csv")
    fp_ibf = os.path.join(fp_agg, "FUEL_indexed_by_building.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_out = os.path.join(fp_dmp, "building.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Building layer have already been exported.")
        return
    
    # read the input data
    df_ibg = pd.read_csv(fp_ibg, index_col = 0)
    df_ibf = pd.read_csv(fp_ibf, index_col = 0)
    
    # load the building layer
    feature = []
    layer_old = QgsVectorLayer(fp_bld, "building", "ogr")
    count = layer_old.featureCount()
    for i, f in enumerate(tqdm(layer_old.getFeatures(), total = count)):
        attr, geom = f.attributeMap(), f.geometry()
        uid = attr["uid"]
        r_grid, r_fuel = df_ibg.iloc[i], df_ibf.iloc[i]
        assert uid == r_grid.name, "Wrong UID!"
        assert uid == r_fuel.name, "Wrong UID!"
        grid_load = r_grid["baseline (MWh)"]
        grid_flex = r_grid["wasteful (MWh)"] - r_grid["efficient (MWh)"]
        fuel_load = r_fuel["baseline (MWh)"]
        fuel_flex = r_fuel["wasteful (MWh)"] - r_fuel["efficient (MWh)"]
        feature.append({
            "attr": [uid, grid_load, grid_flex, fuel_load, fuel_flex],
            "geom": geom
        })
    
    # create the output layer
    layer_new = QgsVectorLayer("MultiPolygon?crs=epsg:4326", "temporary", 
                               "memory")
    layer_new.startEditing()
    layer_new.dataProvider().addAttributes([
        QgsField(name = "uid", type = QMetaType.Type.QString, len = 80),
        QgsField(name = "grid_load", type = QMetaType.Type.Double, len = 80),
        QgsField(name = "grid_flex", type = QMetaType.Type.Double, len = 80),
        QgsField(name = "fuel_load", type = QMetaType.Type.Double, len = 80),
        QgsField(name = "fuel_flex", type = QMetaType.Type.Double, len = 80)
    ])
    for f in tqdm(feature):
        feat = QgsFeature()
        feat.setAttributes(f["attr"])
        feat.setGeometry(f["geom"])
        layer_new.dataProvider().addFeature(feat)
    layer_new.commitChanges()
    # save to geopackage (re-project to EPSG:3857)
    pqt.layer_to_geopackage(layer_new, fp_out, crs = "EPSG:3857")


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
    export_building(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()