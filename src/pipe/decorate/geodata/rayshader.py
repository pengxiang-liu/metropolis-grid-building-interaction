# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates a rayshader to visualize the spatial distribution of 
load demand and flexibility capacity in the city.
"""

import os
import configparser
import argparse
import numpy as np

from tqdm import tqdm
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType

SEASONS = ("spring", "summer", "autumn", "winter")
ENERGY_TYPES = ("grid", "fuel")


# ----------------------------------------------------------------------- #
# export city rayshader
def export_rayshader(config, args, processing, pqt):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "decoration", "rayshader", city)
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_sea = os.path.join(fp_dir, "estimation", "aggregation", "building")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_net = os.path.join(fp_dmp, "fishnet.gpkg")
    fp_int = os.path.join(fp_dmp, "intersection.gpkg")
    fp_ray = os.path.join(fp_tmp, "rayshader.gpkg")
    fp_out = os.path.join(fp_dmp, "rayshader.gpkg")
    for f in (fp_dmp, fp_tmp):
        os.makedirs(f, exist_ok = True)
    if os.path.exists(fp_out):
        print("rayshader layer have already been exported.")
        return
    
    # setup the measurement system
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")  # required for EPSG:4326

    # load the layer and refactor the features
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
    
    # read the data
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    df_sea = {
        typ: pd.read_csv(
            os.path.join(fp_sea, f"load_seasonal_{typ.upper()}.csv"),
            index_col = 0,
            dtype = str,
        )
        for typ in ENERGY_TYPES
    }
    assert all(len(df_bld) == len(df) for df in df_sea.values()), (
        "Mismatched number of buildings"
    )

    # calculate the city rayshader
    fishnet_area = qda.measureArea(list(feats_net.values())[0].geometry())
    # attribute: 
    attr_keys = [f"{typ}_{season}" for typ in ENERGY_TYPES for season in SEASONS]
    # validate uid alignment once before switching to positional NumPy arrays.
    bld_names = df_bld["uid"].astype(str).values
    bld_areas = df_bld["area"].astype(float).values
    for typ, df in df_sea.items():
        if not np.array_equal(df.index.astype(str).values, bld_names):
            raise RuntimeError(f"Mismatched building uid in {typ} data!")

    # precompute building-level flexibility values for all output attributes.
    flex_cols = []
    for typ in ENERGY_TYPES:
        for season in SEASONS:
            pref_cols = [f"{season}_{i} (MWh)" for i in preferences]
            values = df_sea[typ][pref_cols].astype(float)
            flex_cols.append(
                0.5 * (values[f"{season}_excessive (MWh)"] -
                       values[f"{season}_efficient (MWh)"]) / fishnet_area * 1e6
            )
    flex_data = np.column_stack(flex_cols)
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
        flex_data[bld_indices] * area_ratios[:, None],
    )
    # round the attribute values
    attr_info = {
        k: dict(zip(attr_keys, np.round(values, 4).astype(float)))
        for k, values in zip(feats_net, attr_values)
    }
    
    # save the rayshader
    fields = ["row_index", "col_index"] + attr_keys
    layer_map = create_memory_layer("epsg:4326", fields, QMetaType.Type.Double)
    for k, v in feats_net.items():
        feat = QgsFeature()
        feat.setGeometry(v.geometry())
        feat.setAttributes(list(k) + [attr_info[k][name] for name in attr_keys])
        layer_map.dataProvider().addFeature(feat)
    layer_map.commitChanges()
    # save to geopackage (re-project to EPSG:3857)
    pqt.layer_to_geopackage(layer_map, fp_ray, crs = "EPSG:3857")

    # modify outliers
    layer_ray = QgsVectorLayer(fp_ray, "temporary", "ogr")
    feats_ray = [f for f in layer_ray.getFeatures()]
    value_ray = {(int(f["row_index"]), int(f["col_index"])): f for f in feats_ray}
    threshold = {}
    for k in attr_keys:
        data = np.array([float(f[k]) for f in feats_ray])
        threshold[k] = np.percentile(data, 99.95) * 2.5
    layer_out = create_memory_layer("epsg:3857", fields, QMetaType.Type.Double)
    for f in feats_ray:
        attr, geom = f.attributeMap(), f.geometry()
        for k in attr_keys:
            v = float(attr[k])
            if v > threshold[k]:
                row, col = int(attr["row_index"]), int(attr["col_index"])
                neighbor = []
                for row_offset in range(-1, 2):
                    for col_offset in range(-1, 2):
                        if row_offset == 0 and col_offset == 0:
                            continue
                        neighbor_key = (row + row_offset, col + col_offset)
                        if neighbor_key in value_ray:
                            neighbor.append(float(value_ray[neighbor_key][k]))
                if len(neighbor) > 0:
                    attr[k] = np.mean(neighbor)
        feat = QgsFeature()
        feat.setGeometry(geom)
        feat.setAttributes(
            [attr["row_index"], attr["col_index"]] + [float(attr[k]) for k in attr_keys]
        )
        layer_out.dataProvider().addFeature(feat)
    layer_out.commitChanges()
    pqt.layer_to_geopackage(
        layer_out, fp_out, crs = "EPSG:3857"
    )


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
        export_rayshader(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
