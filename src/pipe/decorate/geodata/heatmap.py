# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates a heatmap to visualize the spatial distribution of 
load demand and flexibility capacity in the city.
"""

import os
import configparser
import argparse
import numpy as np

from tqdm import tqdm
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# export city heatmap
def export_heatmap(config, args, processing, pqt):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_agg = os.path.join(fp_dir, "estimation", "aggregation", "building")
    fp_ibg = os.path.join(fp_agg, "load_annual_GRID.csv")
    fp_ibf = os.path.join(fp_agg, "load_annual_FUEL.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_net = os.path.join(fp_dmp, "fishnet.gpkg")
    fp_int = os.path.join(fp_dmp, "intersection.gpkg")
    fp_out = os.path.join(fp_dmp, "heatmap.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Heatmap layer have already been exported.")
        return
    
    # setup the measurement system
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")  # required for EPSG:4326
    
    # read the data
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    df_ibg = pd.read_csv(fp_ibg, index_col = 0, dtype = str)
    df_ibf = pd.read_csv(fp_ibf, index_col = 0, dtype = str)
    # merge
    assert len(df_bld) == len(df_ibg), "Mismatched number of buildings"
    assert len(df_bld) == len(df_ibf), "Mismatched number of buildings"

    # create the fishnet (CRS = EPSG:4326)
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    feats_net = {}
    for f in layer_net.getFeatures():
        row, col = int(f["row_index"]), int(f["col_index"])
        feats_net[(row, col)] = f
    # load the layer and refactor the features
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
    feats_int = {}
    for f in layer_int.getFeatures():
        feats_int.setdefault(f["uid"], []).append(f)

    # calculate the city heatmap
    fishnet_area = qda.measureArea(list(feats_net.values())[0].geometry())
    # attribute: 
    attr_keys = ["grid_load", "grid_flex", "fuel_load", "fuel_flex"]
    pref_cols = [f"{i} (MWh)" for i in preferences]
    # validate uid alignment once before switching to positional NumPy arrays.
    bld_names = df_bld["uid"].astype(str).values
    bld_areas = df_bld["area"].astype(float).values
    if not np.array_equal(df_ibg.index.astype(str).values, bld_names):
        raise RuntimeError("Mismatched building uid in grid data!")
    if not np.array_equal(df_ibf.index.astype(str).values, bld_names):
        raise RuntimeError("Mismatched building uid in fuel data!")

    # precompute building-level load and flexibility values for all output attributes.
    grid_values = df_ibg[pref_cols].astype(float)
    fuel_values = df_ibf[pref_cols].astype(float)
    bld_values = np.column_stack([
        grid_values["typical (MWh)"] / fishnet_area * 1e3,
        0.5 * (grid_values["excessive (MWh)"] -
               grid_values["efficient (MWh)"]) / fishnet_area * 1e3,
        fuel_values["typical (MWh)"] / fishnet_area * 1e3,
        0.5 * (fuel_values["excessive (MWh)"] -
               fuel_values["efficient (MWh)"]) / fishnet_area * 1e3,
    ])

    # flatten building-fishnet intersections into index arrays and area weights.
    bld_index = {uid: i for i, uid in enumerate(bld_names)}
    fishnet_index = {k: i for i, k in enumerate(feats_net)}
    bld_indices, fishnet_indices, area_ratios = [], [], []
    for uid, feats in tqdm(feats_int.items()):
        i = bld_index[str(uid)]
        for f in feats:
            k = (int(f["row_index"]), int(f["col_index"]))
            bld_indices.append(i)
            fishnet_indices.append(fishnet_index[k])
            area_ratios.append(qda.measureArea(f.geometry()) / bld_areas[i])

    bld_indices = np.array(bld_indices, dtype = int)
    fishnet_indices = np.array(fishnet_indices, dtype = int)
    area_ratios = np.array(area_ratios, dtype = float)
    attr_values = np.zeros((len(feats_net), len(attr_keys)), dtype = float)
    # accumulate all building contributions into fishnet cells in one vectorized pass.
    np.add.at(
        attr_values,
        fishnet_indices,
        bld_values[bld_indices] * area_ratios[:, None],
    )
    # round the attribute values
    attr_info = {
        k: dict(zip(attr_keys, np.round(values, 4).astype(float)))
        for k, values in zip(feats_net, attr_values)
    }
    
    # save the heatmap
    layer_map = QgsVectorLayer("Polygon?crs=epsg:4326", "temporary", 
                               "memory")
    layer_map.startEditing()
    layer_map.dataProvider().addAttributes([
        QgsField(name = i, type = QMetaType.Type.Double, len = 80)
        for i in ["row_index", "col_index"] + attr_keys
    ])
    for k, v in feats_net.items():
        feat = QgsFeature()
        feat.setGeometry(v.geometry())
        feat.setAttributes(list(k) + list(attr_info[k].values()))
        layer_map.dataProvider().addFeature(feat)
    layer_map.commitChanges()
    # save to geopackage (re-project to EPSG:3857)
    pqt.layer_to_geopackage(layer_map, fp_out, crs = "EPSG:3857")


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
    parser.add_argument("--max_shape", type = int, default = 250,
                        help = "maximum value of fishnet's shape")
    parser.add_argument("--n_step", type = int, default = 5,
                        help = "number of steps for peak analysis")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["typical", "efficient", "excessive"],
                        help = "operating modes")
    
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
        export_heatmap(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
