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
import tempfile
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
    fp_agg = os.path.join(fp_dir, "estimation", "distillation", "aggregated")
    fp_ibg = os.path.join(fp_agg, "GRID_indexed_by_building.csv")
    fp_ibf = os.path.join(fp_agg, "FUEL_indexed_by_building.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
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
    print("Creating the fishnet and intersection...")
    feats_rep, feats_int = get_fishnet_intersection(config, args, processing)

    # calculate the city heatmap
    print("Calculating the city heatmap...")
    fishnet_area = qda.measureArea(list(feats_rep.values())[0].geometry())
    # attribute: 
    attr_keys = ["grid_load", "grid_flex", "fuel_load", "fuel_flex"]
    attr_info = {k: {i: 0 for i in attr_keys} for k in feats_rep.keys()}
    for i in tqdm(range(len(df_bld))):
        dr_ibg, dr_ibf = df_ibg.iloc[i], df_ibf.iloc[i]
        if len(set([df_bld.iloc[i]["uid"], dr_ibg.name, dr_ibf.name])) != 1:
            raise RuntimeError("Mismatched building uid!")
        # grid
        vg = dr_ibg[[f"{i} (MWh)" for i in preferences]].values.astype(float)
        grid_load = vg[0] / fishnet_area * 1e6  # load density in MWh/km^2
        grid_flex = 0.5 * (vg[2] - vg[1]) / fishnet_area * 1e6  # flexibility in MWh/km^2
        # fuel
        vf = dr_ibf[[f"{i} (MWh)" for i in preferences]].values.astype(float)
        fuel_load = vf[0] / fishnet_area * 1e6  # load density in MWh/km^2
        fuel_flex = 0.5 * (vf[2] - vf[1]) / fishnet_area * 1e6  # flexibility in MWh/km^2
        # distribute the grid energy to fishnet cells
        for f in feats_int[df_bld.iloc[i]["uid"]]:
            attr, geom = f.attributeMap(), f.geometry()
            row_index = int(attr["row_index"])
            col_index = int(attr["col_index"])
            k = (row_index, col_index)
            r = np.round(qda.measureArea(geom) / float(df_bld.iloc[i]["area"]), 2)
            attr_info[k][attr_keys[0]] += np.round(grid_load * r, 2)
            attr_info[k][attr_keys[1]] += np.round(grid_flex * r, 2)
            attr_info[k][attr_keys[2]] += np.round(fuel_load * r, 2)
            attr_info[k][attr_keys[3]] += np.round(fuel_flex * r, 2)
    
    # save the heatmap
    layer_map = QgsVectorLayer("Polygon?crs=epsg:4326", "temporary", 
                               "memory")
    layer_map.startEditing()
    layer_map.dataProvider().addAttributes([
        QgsField(name = i, type = QMetaType.Type.Double, len = 80)
        for i in ["row_index", "col_index"] + attr_keys
    ])
    for k, v in feats_rep.items():
        feat = QgsFeature()
        feat.setGeometry(v.geometry())
        feat.setAttributes(list(k) + list(attr_info[k].values()))
        layer_map.dataProvider().addFeature(feat)
    layer_map.commitChanges()
    # save to geopackage (re-project to EPSG:3857)
    pqt.layer_to_geopackage(layer_map, fp_out, crs = "EPSG:3857")


# ----------------------------------------------------------------------- #
# get the layer of fishnet and the intersection with buildings
def get_fishnet_intersection(config, args, processing):

    # get the arguments
    city = args.city
    max_shape = args.max_shape
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bld = os.path.join(fp_dir, "preparation", "geopackage", 
                          "complex.gpkg|layername=building_crs4326")
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash",
                          next(tempfile._get_candidate_names()))
    fp_cit = os.path.join(fp_dir, "collection", "boundary", f"{city}.geojson")
    fp_bnd = os.path.join(fp_tmp, "city_boundary.gpkg")
    fp_raw = os.path.join(fp_tmp, "fishnet_raw.gpkg")
    fp_clp = os.path.join(fp_tmp, "fishnet_clipped.gpkg")
    fp_sel = os.path.join(fp_tmp, "fishnet_selection.gpkg")
    fp_rep = os.path.join(fp_tmp, "fishnet_reprojected.gpkg")
    fp_int = os.path.join(fp_tmp, "fishnet_intersection.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # re-project the boundary to EPSG:3857
    tool = "native:reprojectlayer"
    para = {"INPUT": fp_cit, "TARGET_CRS": "EPSG:3857", "OUTPUT": fp_bnd}
    processing.run(tool, para)

    # load the boundary
    layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    extent = layer_bnd.extent()
    x_min, x_max = extent.xMinimum(), extent.xMaximum()
    y_min, y_max = extent.yMinimum(), extent.yMaximum()

    # set the fishnet spacing
    qda = QgsDistanceArea()
    # qda.setEllipsoid("WGS84")  # uncomment it for EPSG:4326
    h = qda.measureLine(QgsPointXY(x_min, y_min), QgsPointXY(x_min, y_max))
    w = qda.measureLine(QgsPointXY(x_min, y_min), QgsPointXY(x_max, y_min))
    spacing = (max(h, w) + 1) / max_shape
    
    # create the fishnet
    tool = "native:creategrid"
    para = {"EXTENT": f"{x_min},{x_max},{y_min},{y_max} [EPSG:3857]",
            "HSPACING": spacing, "VSPACING": spacing, 
            "HOVERLAY": 0, "VOVERLAY": 0, "TYPE": 2, 
            "CRS": QgsCoordinateReferenceSystem("EPSG:3857"), 
            "OUTPUT": fp_raw}
    processing.run(tool, para)

    # clip the fishnet
    tool = "native:clip"
    para = {"INPUT": fp_raw, "OVERLAY": fp_bnd, "OUTPUT": fp_clp}
    processing.run(tool, para)

    # reorganize the fishnet
    layer_raw = QgsVectorLayer(fp_raw, "temporary", "ogr")
    layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
    feats_raw = [f for f in layer_raw.getFeatures()]
    feats_clp = [f for f in layer_clp.getFeatures()]
    # check the shape
    max_row_index = np.max([f["row_index"] for f in feats_raw])
    max_col_index = np.max([f["col_index"] for f in feats_raw])
    assert max_shape == max(max_row_index, max_col_index) + 1, "Wrong shape!"

    # filter the fishnet by the boundary
    feats_tmp = []
    feats_ids = [f.id() for f in feats_clp]
    for f in feats_raw:
        if f.id() in feats_ids:
            feats_tmp.append(f)

    # save the fishnet
    layer_tmp = QgsVectorLayer("Polygon?crs=epsg:3857", "temporary", 
                               "memory")
    layer_tmp.startEditing()
    layer_tmp.dataProvider().addAttributes([
        QgsField(name = i, type = QMetaType.Type.QString, len = 250)
        for i in ["row_index", "col_index"]
    ])
    for f in feats_tmp:
        attr = [str(f["row_index"]), str(f["col_index"])]
        feat = QgsFeature()
        feat.setGeometry(f.geometry())
        feat.setAttributes(attr)
        layer_tmp.dataProvider().addFeature(feat)
    layer_tmp.commitChanges()
    pqt.layer_to_geopackage(layer_tmp, fp_sel, crs = "EPSG:3857")

    # re-project the boundary to EPSG:4326
    tool = "native:reprojectlayer"
    para = {"INPUT": fp_sel, "TARGET_CRS": "EPSG:4326", "OUTPUT": fp_rep}
    processing.run(tool, para)

    # intersection
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:intersection"
    para = {"INPUT": fp_bld, "OVERLAY": fp_rep, "OUTPUT": fp_int, 
            "INPUT_FIELDS": [], "OVERLAY_FIELDS": [], "GRID_SIZE": None,
            "OVERLAY_FIELDS_PREFIX": ""}
    processing.run(tool, para, feedback = feedback)

    # load the layer and refactor the features
    layer_rep = QgsVectorLayer(fp_rep, "temporary", "ogr")
    feats_rep = {}
    for f in layer_rep.getFeatures():
        row, col = int(f["row_index"]), int(f["col_index"])
        feats_rep[(row, col)] = f
    # load the layer and refactor the features
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
    feats_int = {}
    for f in layer_int.getFeatures():
        if f["uid"] not in feats_int:
            feats_int[f["uid"]] = []
        feats_int[f["uid"]].append(f)

    # return
    return feats_rep, feats_int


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
                        default = ["baseline", "efficient", "wasteful"],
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
    export_heatmap(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()