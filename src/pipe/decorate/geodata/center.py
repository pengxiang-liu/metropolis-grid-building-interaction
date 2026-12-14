# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the flexibility of buildings in the city center.
"""

import os
import sys
import configparser
import argparse
import tempfile
import numpy as np

from tqdm import tqdm
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# export center
def export_center(config, args, processing, pqt):

    # get the arguments
    city = args.city
    buffer = args.buffer
    n_breaks = args.n_breaks
    # set the candidate name
    cn = next(tempfile._get_candidate_names())
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_ctr = os.path.join(fp_pre, "geopackage", "center.gpkg")
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_bld = os.path.join(fp_dec, "geodata", "building.gpkg")
    fp_out = os.path.join(fp_dec, "geodata", "center.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # get the center layers
    layers = []
    layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
    layer_sub = layer_ctr.dataProvider().subLayers()
    for s in layer_sub:
        layer_name = s.split('!!::!!')[1]
        layers.append(f"{fp_ctr}|layername={layer_name}")
    
    # merge the center layers
    fp_mer = os.path.join(fp_tmp, "center_merged.gpkg")
    tool = "native:mergevectorlayers"
    para = {"LAYERS": layers, "OUTPUT": fp_mer, "CRS": None}
    processing.run(tool, para)

    # reproject the merged layer to Web Mercator
    fp_prj = os.path.join(fp_tmp, "location_projected.gpkg")
    tool = "native:reprojectlayer"
    para = {"INPUT": fp_mer, "OUTPUT": fp_prj, 
            "TARGET_CRS": QgsCoordinateReferenceSystem('EPSG:3857')}
    processing.run(tool, para)

    # create a buffer around the reprojected layer
    fp_buf = os.path.join(fp_tmp, "location_buffered.gpkg")
    tool = "native:buffer"
    para = {"INPUT": fp_prj, "OUTPUT": fp_buf, "DISTANCE": int(buffer), 
            "SEGMENTS": 5, "END_CAP_STYLE": 0, "JOIN_STYLE": 0, 
            "MITER_LIMIT": 2, "DISSOLVE": False}
    processing.run(tool, para)

    # create a bounding box around the buffered layer
    fp_box = os.path.join(fp_tmp, "location_bounding_box.gpkg")
    tool = "native:boundingboxes"
    para = {"INPUT": fp_buf, "OUTPUT": fp_box}
    processing.run(tool, para)

    # clip the building layer to the bounding box
    fp_clp = os.path.join(fp_tmp, "building_clipped.gpkg")
    tool = "native:clip"
    para = {"INPUT": fp_bld, "OUTPUT": fp_clp, "OVERLAY": fp_box}
    processing.run(tool, para)
    
    # intersect the clipped building layer with the bounding box
    fp_bdi = os.path.join(fp_tmp, "building_intersected.gpkg")
    tool = "native:intersection"
    para = {"INPUT": fp_clp, "OUTPUT": fp_bdi, "OVERLAY": fp_box}
    processing.run(tool, para)

    # initialize the information
    info = {}
    layer_box = QgsVectorLayer(fp_box, "temporary", "ogr")
    for f in layer_box.getFeatures():
        info[f["name"]] = {}
        info[f["name"]]["extent"] = f.geometry().boundingBox()
        for n in ["layers", "colors"]:
            info[f["name"]][n] = []
    
    # classify the flexibility
    layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
    qcm = QgsClassificationJenks()
    cla = qcm.classesV2(layer_clp, "grid_flex", n_breaks)[0]
    bnd = [[i.lowerBound(), i.upperBound()] for i in cla]

    # discrete colormap
    colormap = plt.get_cmap("viridis")
    colors = [colormap(i) for i in np.linspace(0, 1, len(bnd))]
    rgb_colors = [tuple(int(c * 255) for c in color[:3]) 
                  for color in colors]

    # determine the information of each building in the city center
    layer_bdi = QgsVectorLayer(fp_bdi, "temporary", "ogr")
    info = {}
    for f in tqdm(layer_bdi.getFeatures(), total = layer_bdi.featureCount()):
        # update the information
        if f["name"] not in info:
            info[f["name"]] = {"attrs": [], "geoms": []}
        # filter by jenks natural breaks
        in_break = False
        for n, b in enumerate(bnd):
            if f["grid_flex"] >= b[0] and f["grid_flex"] <= b[1]:
                in_break = True
                break
        if not in_break:
            raise ValueError("Value out of range of jenks natural breaks.")
        attr = {"uid": f["uid"], "cbd": f["name"], "rgb": rgb_colors[n],
                 "val": f["grid_flex"]}
        geom = pqt.convert_to_crs4326(f.geometry(), original_crs = "EPSG:3857")
        info[f["name"]]["attrs"].append(attr)
        info[f["name"]]["geoms"].append(geom)
    
    # export the information to geopackage
    layers = []
    for name in info:
        fp = os.path.join(fp_tmp, f"{name}.gpkg")
        layers.append(fp)
        attrs, geoms = info[name]["attrs"], info[name]["geoms"]
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms), fp
        )
    
    # package the layers into a single geopackage file
    tool = "native:package"
    para = {"LAYERS": layers, "OUTPUT": fp_out, "OVERWRITE": True,
            "SAVE_STYLES": False, "SAVE_METADATA": False}
    processing.run(tool, para)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--buffer", type = int, default = 1000,
                        help = "buffer distance (in meter)")
    parser.add_argument("--n_breaks", type = int, default = 20,
                        help = "number of breaks for jenks natural breaks")
    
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
        import matplotlib.pyplot as plt

        # main function
        export_center(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
