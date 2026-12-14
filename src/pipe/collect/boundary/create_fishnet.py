# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the fishnet for each city.
"""

import os
import configparser
import argparse

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# create the fishnet
def create_fishnet(config, args, processing, pqt):

    # get the city name
    city = args.city
    hv_shape = f"{args.spacing}x{args.spacing}"
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "boundary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dst = os.path.join(fp_dir, "collection", "boundary")
    fp_dis = os.path.join(fp_dst, "district")
    fp_dmp = os.path.join(fp_dst, "fishnet")
    fp_pkg_3857 = os.path.join(fp_dmp, f"fishnet_{hv_shape}_crs3857.gpkg")
    fp_pkg_4326 = os.path.join(fp_dmp, f"fishnet_{hv_shape}_crs4326.gpkg")
    fp_csv_info = os.path.join(fp_dmp, f"fishnet_{hv_shape}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_csv_info):
        print("Fishnet data have already been collected.")
        return

    # load the boundary
    fp_bnd = os.path.join(fp_dst, f"{city}.geojson")
    vlayer = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    extent = vlayer.extent()
    extent = f"{extent.xMinimum()},{extent.xMaximum()}," + \
             f"{extent.yMinimum()},{extent.yMaximum()} [EPSG:4326]"
    
    # create the initial fishnet
    fp_ini = os.path.join(fp_tmp, "fishnet_initial.gpkg")
    processing.run("native:creategrid", {
        "TYPE": 2,
        "EXTENT": extent,
        "HSPACING": args.spacing,
        "VSPACING": args.spacing,
        "HOVERLAY": 0,
        "VOVERLAY": 0,
        "CRS": QgsCoordinateReferenceSystem("EPSG:3857"),
        "OUTPUT": fp_ini
    })
    # clip the fishnet
    fp_clp = os.path.join(fp_tmp, "fishnet_clipped.gpkg")
    processing.run("native:clip", {
        "INPUT": fp_ini, "OVERLAY": fp_bnd, "OUTPUT": fp_clp
    })

    # create the coordinate transform
    crs_src = QgsCoordinateReferenceSystem("EPSG:4326")
    crs_dst = QgsCoordinateReferenceSystem("EPSG:3857")
    tr = QgsCoordinateTransform(crs_src, crs_dst, QgsProject.instance())
    
    # refactor the fishnet
    layer_ini = QgsVectorLayer(fp_ini, "temporary", "ogr")
    layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
    feats_ini = [f for f in layer_ini.getFeatures()]
    feats_clp = [f for f in layer_clp.getFeatures()]
    feats_bnd = {}
    feats_out = []
    for i in os.listdir(fp_dis):
        x = QgsVectorLayer(os.path.join(fp_dis, i), "temporary", "ogr")
        g = x.getFeature(0).geometry()
        g.transform(tr)
        feats_bnd[i.split(".")[0]] = g
    # filter the fishnet by the boundary
    feats_clp_ids = [f.id() for f in feats_clp]
    for f in feats_ini:
        if f.id() in feats_clp_ids:
            d = []
            for k, v in feats_bnd.items():
                if v.intersects(f.geometry()):
                    d.append(k)
            assert len(d) >= 1, "No district found!"
            feats_out.append([f, str(d)])
    # count the number of features
    len_zfill = len(str(len(feats_out)))

    # save the fishnet
    layer_out = QgsVectorLayer("Polygon?crs=epsg:3857", "temporary", 
                               "memory")
    layer_out.startEditing()
    layer_out.dataProvider().addAttributes([
        QgsField(name = f, type = QMetaType.Type.QString, len = 250) 
        for f in ["zone_id", "district", "row_index", "col_index"]
    ])
    for ind, [f, k] in enumerate(feats_out):
        zone_id = "zone_" + str(ind + 1).zfill(len_zfill)
        row_index = str(f["row_index"])
        col_index = str(f["col_index"])
        feat = QgsFeature()
        feat.setGeometry(f.geometry())
        feat.setAttributes([zone_id, k, row_index, col_index])
        layer_out.dataProvider().addFeature(feat)
    layer_out.commitChanges()
    pqt.layer_to_geopackage(layer_out, fp_pkg_3857, crs = "EPSG:3857")

    # re-projection
    processing.run("native:reprojectlayer", {
        "INPUT": fp_pkg_3857,
        "TARGET_CRS":QgsCoordinateReferenceSystem("EPSG:4326"),
        "OUTPUT": fp_pkg_4326
    })

    # export to csv
    layer = QgsVectorLayer(fp_pkg_4326, "temporary", "ogr")
    field = [f.name() for f in layer.fields()]
    frame = [f.attributes() for f in layer.getFeatures()]
    df = pd.DataFrame(frame, columns = field)
    df.to_csv(fp_csv_info, index = False)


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
        create_fishnet(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
