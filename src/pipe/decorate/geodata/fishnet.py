# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the fishnet layer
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
# export fishnet and building intersection
def export_fishnet(config, args, processing, pqt):

    # get the arguments
    city = args.city
    max_shape = args.max_shape
    cn = next(tempfile._get_candidate_names())
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_pkg = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_pkg, "complex.gpkg|layername=building_crs4326")
    fp_cit = os.path.join(fp_dir, "collection", "boundary", f"{city}.geojson")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_out = os.path.join(fp_dmp, "fishnet.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Fishnet layer have already been exported.")
        return
    
    # re-project the boundary to EPSG:3857
    fp_bnd = os.path.join(fp_tmp, "city_boundary.gpkg")
    if not os.path.exists(fp_bnd):
        tool = "native:reprojectlayer"
        para = {"INPUT": fp_cit, "TARGET_CRS": "EPSG:3857", "OUTPUT": fp_bnd}
        processing.run(tool, para)

    # create the fishnet
    fp_raw = os.path.join(fp_tmp, "fishnet_raw.gpkg")
    if not os.path.exists(fp_raw):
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
        # create the grid (CRS = EPSG:3857)
        tool = "native:creategrid"
        para = {"EXTENT": f"{x_min},{x_max},{y_min},{y_max} [EPSG:3857]",
                "HSPACING": spacing, "VSPACING": spacing, 
                "HOVERLAY": 0, "VOVERLAY": 0, "TYPE": 2, 
                "CRS": QgsCoordinateReferenceSystem("EPSG:3857"), 
                "OUTPUT": fp_raw}
        processing.run(tool, para)

    # clip the fishnet
    fp_clp = os.path.join(fp_tmp, "fishnet_clipped.gpkg")
    if not os.path.exists(fp_clp):
        tool = "native:clip"
        para = {"INPUT": fp_raw, "OVERLAY": fp_bnd, "OUTPUT": fp_clp}
        processing.run(tool, para)

    # select features
    fp_sel = os.path.join(fp_tmp, "fishnet_selection.gpkg")
    if not os.path.exists(fp_sel):
        # reorganize the fishnet
        layer_raw = QgsVectorLayer(fp_raw, "temporary", "ogr")
        layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
        feats_raw = [f for f in layer_raw.getFeatures()]
        feats_clp = [f for f in layer_clp.getFeatures()]
        # check the shape
        max_row_index = np.max([f["row_index"] for f in feats_raw])
        max_col_index = np.max([f["col_index"] for f in feats_raw])
        assert max_shape == max(max_row_index, max_col_index) + 1, "Error!"
        # filter the fishnet by the boundary
        feats_tmp = []
        feats_ids = [f.id() for f in feats_clp]
        for f in feats_raw:
            if f.id() in feats_ids:
                feats_tmp.append(f)
        # save the fishnet
        layer_tmp = create_memory_layer(
            "epsg:3857", ["row_index", "col_index"], QMetaType.Type.QString
        )
        for f in feats_tmp:
            attr = [str(f["row_index"]), str(f["col_index"])]
            feat = QgsFeature()
            feat.setGeometry(f.geometry())
            feat.setAttributes(attr)
            layer_tmp.dataProvider().addFeature(feat)
        layer_tmp.commitChanges()
        pqt.layer_to_geopackage(layer_tmp, fp_sel, crs = "EPSG:3857")

    # re-project the boundary to EPSG:4326
    if not os.path.exists(fp_out):
        tool = "native:reprojectlayer"
        para = {"INPUT": fp_sel, "OUTPUT": fp_out, 
                "TARGET_CRS": "EPSG:4326"}
        processing.run(tool, para)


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
        export_fishnet(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
